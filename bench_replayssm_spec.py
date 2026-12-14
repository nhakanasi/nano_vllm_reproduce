"""Kernel-level profiler for speculative decoding: ReplaySSM vs the baseline Mamba-2 verify step.

Times one Mamba layer's SSM verify step (no in_proj / conv / norm) for a window of
W = 1 + num_spec tokens per sequence, each measured as a CUDA graph.

  baseline  vLLM's scheme: read the committed state, run W tokens, write W states (one per
            window position, so any accepted prefix can be resumed).
  replay    ReplaySSM spec (Megatron port): read S_0 plus the ring, write W ring entries,
            rebuild S_0 only on flush steps; rollback is a cursor move.

There is no draft model. A fake draft source fixes how many drafts each row accepts per
step: each draft is accepted with probability alpha, stopping at the first rejection. A
fixed sequence of acceptance draws is captured into the graph, so both kernels replay
the same steps. Times are per verify step and per committed token (bonus + accepted
drafts); per-token time is what decides throughput.

Small batches rotate through several layer copies so the state cannot stay in L2.

Examples:
  python bench_replayssm_spec.py --window 1,2,4,8 --alpha 0.6,0.8 --buffer-len 8,16,32,64
  python bench_replayssm_spec.py --batch 64 --window 4 --alpha 0.7 --buffer-len 4,8,12,16,20,24,28,32,48,60
  python bench_replayssm_spec.py --batch 64 --window 4 --buffer-len 28 --sweep-launch
"""

import argparse
import csv
import itertools
import json
import os

import torch
import triton

from nanovllm.layers.mamba.replayssm_spec import (
    ReplaySSMSpecBuffers,
    replayssm_spec_launch_config,
    replayssm_spec_update,
)
from nanovllm.layers.mamba.ssu import selective_state_update_spec


def parse_list(s, typ=int):
    return [typ(v) for v in s.split(",") if v]


def time_graph(fn, iters: int, warmup: int = 2) -> float:
    """Capture fn() in a CUDA graph; return mean ms per replay."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(warmup):
        g.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def fake_acceptance(steps: int, batch: int, window: int, alpha: float, seed: int = 0) -> torch.Tensor:
    """(steps, batch) accepted drafts: leading run of Bernoulli(alpha) successes over W-1 drafts."""
    g = torch.Generator().manual_seed(seed)
    hits = torch.rand(steps, batch, window - 1, generator=g) < alpha
    return hits.int().cumprod(-1).sum(-1).to(torch.int32).cuda()


class Layer:
    """One Mamba layer's verify-step tensors for `batch` rows."""

    def __init__(self, batch, W, H, P, N, G, dtype, state_dtype, ring_len):
        dev = "cuda"
        tokens = batch * W
        self.batch, self.W = batch, W
        self.conv = torch.randn(tokens, H * P + 2 * G * N, device=dev, dtype=dtype)
        self.dt = torch.randn(tokens, H, device=dev, dtype=dtype)
        self.out = torch.empty(tokens, H, P, device=dev, dtype=dtype)
        self.A = -torch.rand(H, device=dev) * 8 - 1
        self.D = torch.randn(H, device=dev)
        self.dt_bias = torch.rand(H, device=dev) - 3
        d_inner = H * P
        c = self.conv.view(batch, W, -1)
        self.x = c[..., :d_inner].view(batch, W, H, P)
        self.B = c[..., d_inner:d_inner + G * N].view(batch, W, G, N)
        self.C = c[..., d_inner + G * N:].view(batch, W, G, N)
        if ring_len is None:  # baseline: W state slots per row
            self.state = torch.randn(batch * W, H, P, N, device=dev).mul_(0.1).to(state_dtype)
            self.slots = torch.arange(batch * W, device=dev, dtype=torch.int32).view(batch, W)
        else:  # replay: one checkpoint per row + the ring
            self.state = torch.randn(batch, H, P, N, device=dev).mul_(0.1).to(state_dtype)
            self.post_conv = torch.randn(batch, ring_len, H * P + G * N, device=dev, dtype=dtype)
            self.dt_cache = torch.randn(batch, H, ring_len, device=dev)


def shapes_from_args(args):
    if args.model:
        with open(os.path.join(os.path.expanduser(args.model), "config.json")) as f:
            c = json.load(f)
        return c["mamba_num_heads"], c["mamba_head_dim"], c["ssm_state_size"], c["n_groups"]
    return args.nheads, args.headdim, args.dstate, args.ngroups


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch", default="1,16,64")
    p.add_argument("--window", default="2,4,8", help="W = 1 + num_spec tokens per verify step")
    p.add_argument("--alpha", default="0.6,0.8", help="per-draft acceptance probability")
    p.add_argument("--buffer-len", default="8,16,32,64", help="committed-history capacity B (B >= W)")
    p.add_argument("--state-dtype", default="float32,bfloat16")
    p.add_argument("--dtype", default="bfloat16", help="activation / ring dtype")
    p.add_argument("--model", default=None, help="model dir with config.json (overrides the shape flags)")
    p.add_argument("--nheads", type=int, default=112)
    p.add_argument("--headdim", type=int, default=64)
    p.add_argument("--dstate", type=int, default=128)
    p.add_argument("--ngroups", type=int, default=8)
    p.add_argument("--steps", type=int, default=64, help="verify steps captured per graph")
    p.add_argument("--layers", type=int, default=1, help="scale reported times by this many Mamba layers")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--sweep-launch", action="store_true", help="also sweep ReplaySSM launch configs")
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    H, P, N, G = shapes_from_args(args)
    dtype = getattr(torch, args.dtype)
    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    print(f"shape H={H} P={P} N={N} G={G} dtype={args.dtype} steps/graph={args.steps}  "
          f"(us per verify step and per committed token, x{args.layers} layer(s))")
    rows = []

    for sd_name, batch, W in itertools.product(parse_list(args.state_dtype, str), parse_list(args.batch),
                                                parse_list(args.window)):
        state_dtype = getattr(torch, sd_name)
        state_bytes = batch * H * P * N * state_dtype.itemsize
        copies = min(32, max(1, -(-2 * l2_bytes // state_bytes)))
        scale = 1000.0 * args.layers / (copies * args.steps)  # graph ms -> us per layer-step

        base_layers = [Layer(batch, W, H, P, N, G, dtype, state_dtype, None) for _ in range(copies)]
        for alpha in parse_list(args.alpha, float) if W > 1 else [0.0]:
            acc = fake_acceptance(args.steps, batch, W, alpha)
            num_acc = acc + 1  # tokens committed per step
            tok_per_step = num_acc.float().mean().item()

            def baseline():
                for t in range(args.steps):
                    prev = num_acc[t - 1] if t else num_acc[-1]
                    for l in base_layers:
                        selective_state_update_spec(l.state, l.x, l.dt.view(batch, W, H), l.dt_bias, l.A, l.B,
                                                    l.C, l.D, l.out.view(batch, W, H, P), l.slots, prev)
            base = time_graph(baseline, args.iters) * scale

            for Bl in parse_list(args.buffer_len):
                if Bl < W:
                    continue
                ring_len = triton.next_power_of_2(Bl + W)
                layers = [Layer(batch, W, H, P, N, G, dtype, state_dtype, ring_len) for _ in range(copies)]
                bufs = ReplaySSMSpecBuffers.allocate(batch, batch, G, Bl, W)
                idx = torch.arange(batch, device="cuda", dtype=torch.int32)
                qsl = torch.arange(0, (batch + 1) * W, W, device="cuda", dtype=torch.int32)

                # Flush steps per graph, from a host replay of the commit rule (rows differ).
                wp, fl, flushes = [0] * batch, [0] * batch, 0
                acc_h = acc.tolist()
                for t in range(args.steps):
                    for b in range(batch):
                        flushes += fl[b]
                        n = acc_h[t][b] + 1
                        wp[b] = n if fl[b] else wp[b] + n
                        fl[b] = int(wp[b] + 2 * W > Bl + W)
                flush_frac = flushes / (args.steps * batch)

                launches = [None]
                if args.sweep_launch:
                    launches = [{"verify": (bv, nv, tv, 2), "flush": (bf, nf, tf, 2)}
                                for bv, nv, tv, bf, nf, tf in itertools.product(
                                    [16, 32, 64], [2, 4], [32, 64], [16, 32, 64], [1, 2, 4], [64, 128])]
                for launch in launches:
                    def replay():
                        bufs.reset_slots(idx)  # every replay starts from empty rings, as the host replay
                        for t in range(args.steps):
                            for l in layers:
                                replayssm_spec_update(l.state, l.conv, l.dt, l.dt_bias, l.A, l.D, l.out, qsl, idx,
                                                      l.post_conv, l.dt_cache, bufs, G, launch)
                            bufs.commit(acc[t], idx)
                    try:
                        t_rep = time_graph(replay, args.iters) * scale
                    except Exception as e:  # e.g. out of shared memory for a big tile
                        print(f"  skip launch {launch}: {type(e).__name__}: {str(e)[:300]}")
                        continue
                    if launch is None:
                        launch_s = "default"
                    else:
                        launch_s = "v{}/{}/{} f{}/{}/{}".format(*launch["verify"][:3], *launch["flush"][:3])
                    row = dict(state_dtype=sd_name, batch=batch, W=W, alpha=alpha, B=Bl, ring=ring_len,
                               tok_per_step=round(tok_per_step, 3), flush_frac=round(flush_frac, 3),
                               launch=launch_s, baseline_us=round(base, 2), replay_us=round(t_rep, 2),
                               baseline_us_per_tok=round(base / tok_per_step, 2),
                               replay_us_per_tok=round(t_rep / tok_per_step, 2), speedup=round(base / t_rep, 3))
                    rows.append(row)
                    print(f"  state={sd_name:8s} batch={batch:4d} W={W} alpha={alpha:.2f} tok/step={tok_per_step:4.2f} "
                          f"B={Bl:3d} ring={ring_len:3d} flush={flush_frac:4.2f} {launch_s:22s} "
                          f"baseline={base:8.2f} replay={t_rep:8.2f} speedup={base / t_rep:5.2f}x")
                del layers, bufs
                torch.cuda.empty_cache()
        del base_layers
        torch.cuda.empty_cache()

    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
