"""Kernel-level profiler: ReplaySSM vs the baseline Mamba-2 decode step.

Times one Mamba layer's SSM update (no in_proj / conv / norm), each measured as a CUDA
graph so launch overhead matches CUDA-graph decode. Small batches rotate through several
layer copies so the state cannot stay resident in L2, as it can't in a real model.

  cycle   per-step time averaged over a full ring cycle (L-1 normal steps + 1 flush),
          the number that decides whether a buffer length L pays off.
  perpos  time of a single step at each ring position p = 0..L-1 (p = L-1 is the
          flush), the raw data for a cost model of L.

Shapes default to Nemotron-H-4B (H=112, P=64, N=128, G=8); pass --model to read them
from a config.json directory instead.

Examples:
  python bench_replayssm.py --batch 1,8,32,128 --buffer-len 4,8,16,32,64
  python bench_replayssm.py --mode perpos --batch 64 --buffer-len 32 --csv perpos.csv
  python bench_replayssm.py --batch 64 --buffer-len 16 --sweep-launch
"""

import argparse
import csv
import itertools
import json
import os

import torch

from nanovllm.layers.mamba.replayssm import ReplaySSMBuffers, replayssm_launch_config, replayssm_update
from nanovllm.layers.mamba.ssu import selective_state_update


def parse_list(s, typ=int):
    return [typ(v) for v in s.split(",") if v]


def time_graph(fn, iters: int, warmup: int = 3) -> float:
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


class Layer:
    """One Mamba layer's decode tensors for `batch` rows, each on its own slot."""

    def __init__(self, batch, H, P, N, G, L, dtype, state_dtype):
        dev = "cuda"
        self.L = L
        self.state = torch.randn(batch, H, P, N, device=dev).mul_(0.1).to(state_dtype)
        self.x = torch.randn(batch, H, P, device=dev, dtype=dtype)
        self.dt = torch.randn(batch, H, device=dev, dtype=dtype)
        self.B = torch.randn(batch, G, N, device=dev, dtype=dtype)
        self.C = torch.randn(batch, G, N, device=dev, dtype=dtype)
        self.out = torch.empty_like(self.x)
        self.A = -torch.rand(H, device=dev) * 8 - 1
        self.D = torch.randn(H, device=dev)
        self.dt_bias = torch.rand(H, device=dev) - 3
        self.idx = torch.arange(batch, device=dev)
        self.x_cache = torch.randn(batch, H, L, P, device=dev, dtype=dtype)
        self.B_cache = torch.randn(batch, G, L, N, device=dev, dtype=dtype)
        self.dt_cache = torch.rand(batch, H, L, device=dev) * 0.1
        self.buf = ReplaySSMBuffers(
            buffer_len=L,
            ring_pos=torch.zeros(batch, dtype=torch.int32, device=dev),
            write_pos=torch.zeros(batch, dtype=torch.int32, device=dev),
            is_flush=torch.zeros(batch, dtype=torch.int8, device=dev),
            bc_pre=torch.zeros(batch, G, L, dtype=torch.float32, device=dev),
        )

    def baseline_step(self, launch=None):
        selective_state_update(self.state, self.x, self.dt, self.dt_bias, self.A, self.B, self.C, self.D,
                               self.out, self.idx, launch=launch)

    def replay_step(self, launch=None):
        self.buf.plan(self.idx)
        replayssm_update(self.state, self.x, self.dt, self.dt_bias, self.A, self.B, self.C, self.D,
                         self.out, self.idx, self.x_cache, self.dt_cache, self.B_cache, self.buf, launch=launch)


def shapes_from_args(args):
    if args.model:
        with open(os.path.join(os.path.expanduser(args.model), "config.json")) as f:
            c = json.load(f)
        return c["mamba_num_heads"], c["mamba_head_dim"], c["ssm_state_size"], c["n_groups"]
    return args.nheads, args.headdim, args.dstate, args.ngroups


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["cycle", "perpos"], default="cycle")
    p.add_argument("--batch", default="1,4,16,64,128")
    p.add_argument("--buffer-len", default="4,8,16,32,64")
    p.add_argument("--state-dtype", default="float32,bfloat16")
    p.add_argument("--dtype", default="bfloat16", help="activation / ring dtype")
    p.add_argument("--model", default=None, help="model dir with config.json (overrides the shape flags)")
    p.add_argument("--nheads", type=int, default=112)
    p.add_argument("--headdim", type=int, default=64)
    p.add_argument("--dstate", type=int, default=128)
    p.add_argument("--ngroups", type=int, default=8)
    p.add_argument("--layers", type=int, default=1, help="scale reported times by this many Mamba layers")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--sweep-launch", action="store_true", help="also sweep ReplaySSM launch configs")
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    H, P, N, G = shapes_from_args(args)
    dtype = getattr(torch, args.dtype)
    rows = []
    print(f"shape H={H} P={P} N={N} G={G} dtype={args.dtype} mode={args.mode}  "
          f"(times in us per step, x{args.layers} layer(s))")

    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    for state_dtype_name, batch, L in itertools.product(parse_list(args.state_dtype, str), parse_list(args.batch),
                                                       parse_list(args.buffer_len)):
        state_dtype = getattr(torch, state_dtype_name)
        # A model walks many layers' states per step, so none stays in L2. Rotate through
        # enough layer copies (> 2x L2) that this holds here too.
        state_bytes = batch * H * P * N * state_dtype.itemsize
        copies = min(64, max(1, -(-2 * l2_bytes // state_bytes)))
        layers = [Layer(batch, H, P, N, G, L, dtype, state_dtype) for _ in range(copies)]
        layer = layers[0]
        scale = 1000.0 * args.layers / copies  # ms -> us per layer-step, times --layers
        base = time_graph(lambda: [l.baseline_step() for _ in range(L) for l in layers], args.iters) / L * scale

        if args.mode == "cycle":
            launches = [None]
            if args.sweep_launch:
                launches = [(bm, nw, nf, fl, ns) for bm, nw, nf, fl, ns in itertools.product(
                    [16, 32, 64], [1, 2, 4], [32, 64, 128], [64, 128], [1, 2])]
            for launch in launches:
                for l in layers:
                    l.buf.ring_pos.zero_()
                try:
                    t = time_graph(lambda: [l.replay_step(launch) for _ in range(L) for l in layers], args.iters) / L * scale
                except Exception as e:  # e.g. out of shared memory for a big tile
                    print(f"  skip launch {launch}: {type(e).__name__}")
                    continue
                cfg = launch or replayssm_launch_config(N, P, L, batch)
                row = dict(state_dtype=state_dtype_name, batch=batch, L=L, launch="/".join(map(str, cfg)),
                           baseline_us=round(base, 2), replay_us=round(t, 2), speedup=round(base / t, 3))
                rows.append(row)
                print(f"  state={state_dtype_name:8s} batch={batch:4d} L={L:3d} launch={row['launch']:14s} "
                      f"baseline={base:8.2f} replay={t:8.2f} speedup={base / t:5.2f}x")
        else:
            for pos in range(L):
                def one_step(pos=pos):
                    for l in layers:
                        l.buf.ring_pos.fill_(pos)
                        l.replay_step()
                t = time_graph(one_step, args.iters) * scale
                row = dict(state_dtype=state_dtype_name, batch=batch, L=L, pos=pos, flush=int(pos == L - 1),
                           baseline_us=round(base, 2), replay_us=round(t, 2))
                rows.append(row)
                print(f"  state={state_dtype_name:8s} batch={batch:4d} L={L:3d} pos={pos:3d}"
                      f"{' (flush)' if pos == L - 1 else '        '} baseline={base:8.2f} replay={t:8.2f}")
        del layer, layers
        torch.cuda.empty_cache()

    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
