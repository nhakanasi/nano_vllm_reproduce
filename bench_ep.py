"""Expert-parallel MoE on nano-vllm: accuracy check and benchmarks, NCCL vs ThunderEP.

  # 1. Reference tokens from Hugging Face transformers (greedy), once per model/dtype
  python bench_ep.py hf-ref --out ref.json
  # 2. Same prompts through nano-vllm; reports how many greedy tokens match the reference
  python bench_ep.py check --ref ref.json                                 # 1 GPU, no EP
  python bench_ep.py check --ref ref.json --ep 2 --ep-comm thunderep      # 2 ranks
  # 2b. Is each first difference a near-tie? HF scores both continuations at that position
  python bench_ep.py check --ref ref.json --save cand.json && python bench_ep.py margin --ref ref.json --cand cand.json
  # 3. End-to-end: TTFT, TPOT, throughput (offline batch, all requests arrive at t = 0)
  python bench_ep.py bench --ep 2 --ep-comm nccl --num-seqs 24 --input-len 1024 --output-len 256
  # 4. Collectives alone (paper Sec. 5.2): All-Gather / Reduce-Scatter latency per size
  python bench_ep.py comm --ep 2 --ep-comm thunderep
  # 5. Where a step's time goes: GPU ms per model region, one prefill and one decode step
  python bench_ep.py profile --ep 2 --ep-comm thunderep --num-seqs 48 --input-len 1024 --output-len 16

Common flags: --model, --dtype (float16 on T4), --eager, --num-kvcache-blocks (needed when
several ranks share one GPU), --thunderep-reduce {gpu,cpu,auto}, --thunderep-no-overlap.
"""

import argparse
import json
import os
import statistics
import time
from random import randint, seed

GREEDY = 1e-6   # nano-vllm rejects temperature 0; this is argmax in practice
PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a short Python function that checks whether a number is prime.",
    "List five countries in South-East Asia and their capitals.",
    "What is the difference between a process and a thread?",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Give three tips for writing readable code.",
    "Translate 'good morning, how are you?' into French and Spanish.",
    "Why do GPUs speed up deep learning?",
]


def chat_prompts(tokenizer):
    return [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                          add_generation_prompt=True) for p in PROMPTS]


def build_llm(args):
    from nanovllm import LLM
    return LLM(
        os.path.expanduser(args.model),
        enforce_eager=args.eager,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        expert_parallel_size=args.ep,
        ep_comm=args.ep_comm,
        thunderep_reduce=args.thunderep_reduce,
        thunderep_chunks=args.thunderep_chunks,
        thunderep_overlap=not args.thunderep_no_overlap,
        num_kvcache_blocks=args.num_kvcache_blocks,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )


def label(args):
    if args.ep == 1:
        return "1 GPU (no EP)"
    extra = ""
    if args.ep_comm == "thunderep":
        overlap = args.thunderep_reduce == "gpu" and not args.thunderep_no_overlap
        extra = f", reduce={args.thunderep_reduce}" + (", overlap" if overlap else "")
    return f"EP={args.ep} {args.ep_comm}{extra}"


def load_hf(path, dtype_name):
    """HF model on the GPU; transformers < 4.56 spells the dtype argument torch_dtype."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    dtype = getattr(torch, dtype_name or "bfloat16")
    major, minor = (int(v) for v in transformers.__version__.split(".")[:2])
    kw = {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}
    return AutoModelForCausalLM.from_pretrained(path, **kw).cuda().eval()


# ---- accuracy ----------------------------------------------------------------------------

def hf_ref(args):
    import torch
    from transformers import AutoTokenizer
    path = os.path.expanduser(args.model)
    tok = AutoTokenizer.from_pretrained(path)
    model = load_hf(path, args.dtype)
    outs = []
    for p in chat_prompts(tok):
        ids = tok(p, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=args.output_len, do_sample=False)
        outs.append(gen[0, ids.shape[1]:].tolist())
    with open(args.out, "w") as f:
        json.dump({"dtype": args.dtype, "tokens": outs}, f)
    print(f"reference written to {args.out}; first completion: {tok.decode(outs[0])!r}")


def check(args):
    from nanovllm import SamplingParams
    llm = build_llm(args)
    with open(args.ref) as f:
        ref = json.load(f)["tokens"]
    outs = llm.generate(chat_prompts(llm.tokenizer), SamplingParams(temperature=GREEDY, max_tokens=args.output_len),
                        use_tqdm=False)
    # Greedy decoding diverges for good at the first token that differs (often a near-tie
    # flipped by rounding), so report the length of the matching prefix per prompt.
    prefix = []
    for o, r in zip(outs, ref):
        n = next((i for i, (a, b) in enumerate(zip(o["token_ids"], r)) if a != b), min(len(r), len(o["token_ids"])))
        prefix.append(n)
    full = sum(n == len(r) for n, r in zip(prefix, ref))
    print(f"[{label(args)}] greedy tokens matching the HF reference before the first difference: {prefix}")
    print(f"  {full}/{len(ref)} prompts identical for all {args.output_len} tokens; "
          f"mean matching prefix {statistics.mean(prefix):.1f}")
    print(f"  sample: {outs[0]['text'][:200]!r}")
    if args.save:
        with open(args.save, "w") as f:
            json.dump({"tokens": [o["token_ids"] for o in outs]}, f)


def margin(args):
    """At each prompt's first differing token, HF's logit for its own pick minus its logit
    for the candidate's pick. A gap near 0 is a near-tie that rounding can flip; a large
    gap means the candidate computed something different (a bug)."""
    import torch
    from transformers import AutoTokenizer
    path = os.path.expanduser(args.model)
    tok = AutoTokenizer.from_pretrained(path)
    model = load_hf(path, args.dtype)
    ref = json.load(open(args.ref))["tokens"]
    cand = json.load(open(args.cand))["tokens"]
    gaps = []
    for prompt, r, c in zip(chat_prompts(tok), ref, cand):
        n = next((i for i, (a, b) in enumerate(zip(r, c)) if a != b), None)
        if n is None:
            continue
        ids = torch.tensor([tok(prompt).input_ids + r[:n]], device="cuda")
        with torch.no_grad():
            logits = model(ids).logits[0, -1].float()
        gap = (logits[r[n]] - logits[c[n]]).item()
        gaps.append(gap)
        print(f"  token {n:3d}: HF {tok.decode(r[n])!r} vs candidate {tok.decode(c[n])!r}, logit gap {gap:.3f}")
    if gaps:
        print(f"max gap {max(gaps):.3f} (bf16 logits carry ~0.1-0.3 of noise at this scale)")


# ---- end-to-end benchmark ----------------------------------------------------------------

def bench(args):
    from nanovllm import SamplingParams
    from nanovllm.engine.sequence import Sequence
    llm = build_llm(args)
    seed(0)
    prompts = [[randint(0, 20000) for _ in range(args.input_len)] for _ in range(args.num_seqs)]
    sp = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.output_len)
    llm.generate([[1, 2, 3]], SamplingParams(max_tokens=4), use_tqdm=False)    # warm up

    seqs = [Sequence(p, sp) for p in prompts]
    first_token, finished = {}, {}
    prefill_time = decode_time = 0.0
    t0 = time.perf_counter()
    for s in seqs:
        llm.scheduler.add(s)
    while not llm.is_finished():
        t = time.perf_counter()
        _, num_tokens = llm.step()
        now = time.perf_counter()
        if num_tokens > 0:
            prefill_time += now - t
        else:
            decode_time += now - t
        for s in seqs:
            if s.seq_id not in first_token and s.num_completion_tokens >= 1:
                first_token[s.seq_id] = now - t0
            if s.seq_id not in finished and s.is_finished:
                finished[s.seq_id] = now - t0
    runtime = time.perf_counter() - t0

    ttft = sorted(first_token.values())
    tpot = [(finished[s.seq_id] - first_token[s.seq_id]) / (args.output_len - 1) for s in seqs]
    out_tokens = args.num_seqs * args.output_len
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]
    print(f"[{label(args)}] {args.num_seqs} requests x {args.input_len} in / {args.output_len} out, "
          f"{'eager' if args.eager else 'CUDA graphs'}")
    print(f"  runtime {runtime:.2f} s | {args.num_seqs / runtime:.2f} req/s | "
          f"{out_tokens / runtime:.1f} output tok/s | {args.num_seqs * (args.input_len + args.output_len) / runtime:.1f} total tok/s")
    print(f"  TTFT mean {statistics.mean(ttft) * 1e3:.1f} ms, p50 {q(ttft, .5) * 1e3:.1f}, p90 {q(ttft, .9) * 1e3:.1f}, "
          f"max {ttft[-1] * 1e3:.1f}")
    print(f"  TPOT mean {statistics.mean(tpot) * 1e3:.2f} ms | decode {out_tokens / max(decode_time, 1e-9):.1f} tok/s "
          f"over {decode_time:.2f} s | prefill {args.num_seqs * args.input_len / max(prefill_time, 1e-9):.1f} tok/s "
          f"over {prefill_time:.2f} s")
    if args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a") as f:
            if new:
                f.write("config,num_seqs,input_len,output_len,runtime_s,req_s,out_tok_s,ttft_mean_ms,ttft_p90_ms,tpot_mean_ms,prefill_s,decode_s\n")
            f.write(f"{label(args)},{args.num_seqs},{args.input_len},{args.output_len},{runtime:.3f},"
                    f"{args.num_seqs / runtime:.3f},{out_tokens / runtime:.1f},{statistics.mean(ttft) * 1e3:.1f},"
                    f"{q(ttft, .9) * 1e3:.1f},{statistics.mean(tpot) * 1e3:.2f},{prefill_time:.3f},{decode_time:.3f}\n")


# ---- step profile ------------------------------------------------------------------------

# Which steps get instrumented, by (phase, index within that phase). Plain steps are only
# wall-timed, so their times are free of instrumentation overhead. Decode steps 0-7 run
# with CUDA graphs (as in serving); from step 8 decode runs eager, because per-region
# events cannot be recorded inside a replayed graph. Step 8 warms up the eager path.
PROFILE_PLAN = {("prefill", 1): "regions", ("prefill", 2): "kernels",
                ("decode", 10): "regions", ("decode", 11): "kernels"}
EAGER_DECODE_FROM, EAGER_DECODE_TO = 8, 11
GROUPS = [("attention", "attn."), ("MoE experts", "moe."), ("EP comm", "comm."),
          ("norm + embed", ("norm", "embed")), ("lm_head + sample", ("lm_head", "sample")),
          ("host (prepare, token gather)", "host."), ("graph replay", "graph.")]


def _print_regions(title, per_rank):
    names = sorted({n for r in per_rank for n in r["regions"]}, key=lambda n: -per_rank[0]["regions"].get(n, [0])[0])
    ranks = range(len(per_rank))
    print(f"\n{title}\n  {'region':30s}" + "".join(f"{f'rank{i} ms':>11s}" for i in ranks) + f"{'share r0':>10s}")
    total0 = per_rank[0]["total_ms"]
    for n in names:
        ms = [r["regions"].get(n, [0.0, 0])[0] for r in per_rank]
        print(f"  {n:30s}" + "".join(f"{m:11.2f}" for m in ms) + f"{100 * ms[0] / total0:9.1f}%")
    print("  " + "-" * (30 + 11 * len(per_rank) + 10))
    for label_, prefix in GROUPS:
        ms = [sum(v[0] for n, v in r["regions"].items() if n.startswith(prefix)) for r in per_rank]
        if any(ms):
            print(f"  {label_:30s}" + "".join(f"{m:11.2f}" for m in ms) + f"{100 * ms[0] / total0:9.1f}%")
    other = [r["total_ms"] - sum(v[0] for v in r["regions"].values()) for r in per_rank]
    print(f"  {'other (untimed, idle gaps)':30s}" + "".join(f"{m:11.2f}" for m in other) + f"{100 * other[0] / total0:9.1f}%")
    print(f"  {'step total (GPU clock)':30s}" + "".join(f"{r['total_ms']:11.2f}" for r in per_rank))


def _print_kernels(title, per_rank):
    for i, r in enumerate(per_rank):
        print(f"\n{title}, rank {i}: top kernels by GPU time (all kernels: {r['kernel_total_ms']:.2f} ms)")
        for name, count, ms in r["kernels"]:
            print(f"  {ms:9.2f} ms {count:6d}x  {name[:90]}")


def profile(args):
    """Breaks one prefill step and one decode step down by model region, on every rank."""
    from nanovllm import SamplingParams
    from nanovllm.engine.sequence import Sequence
    llm = build_llm(args)
    runner = llm.model_runner
    seed(0)
    prompts = [[randint(0, 20000) for _ in range(args.input_len)] for _ in range(args.num_seqs)]
    sp = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.output_len)
    llm.generate([[1, 2, 3]], SamplingParams(max_tokens=4), use_tqdm=False)    # warm up
    for p in prompts:
        llm.scheduler.add(Sequence(p, sp))

    count = {"prefill": 0, "decode": 0}
    walls = {"prefill": [], "decode (CUDA graphs)": [], "decode (eager)": []}
    report = {"label": label(args), "steps": []}
    print(f"[{label(args)}] profile: {args.num_seqs} requests x {args.input_len} in / {args.output_len} out, "
          f"max_num_batched_tokens {args.max_num_batched_tokens}")
    while not llm.is_finished():
        seqs, is_prefill = llm.scheduler.schedule()
        phase = "prefill" if is_prefill else "decode"
        i = count[phase]
        count[phase] += 1
        eager_decode = phase == "decode" and EAGER_DECODE_FROM <= i <= EAGER_DECODE_TO and not args.eager
        if eager_decode and i == EAGER_DECODE_FROM:
            runner.call("set_eager", True)
        kind = PROFILE_PLAN.get((phase, i))
        if kind:
            runner.call("prof_begin", kind)
        t = time.perf_counter()
        token_ids = runner.call("run", seqs, is_prefill)
        wall = (time.perf_counter() - t) * 1e3
        tokens = sum(s.num_scheduled_tokens for s in seqs) if is_prefill else len(seqs)
        if kind:
            per_rank = runner.call("prof_end")
            title = f"=== {phase} step {i}: {tokens} tokens over {args.ep} rank(s), {'eager' if phase == 'prefill' or eager_decode or args.eager else 'graphs'} ==="
            (_print_regions if kind == "regions" else _print_kernels)(title, per_rank)
            report["steps"].append({"phase": phase, "index": i, "tokens": tokens, "kind": kind, "ranks": per_rank})
        else:
            key = "prefill" if is_prefill else ("decode (eager)" if eager_decode or args.eager else "decode (CUDA graphs)")
            walls[key].append((tokens, wall))
        llm.scheduler.postprocess(seqs, token_ids, is_prefill)
        if eager_decode and i == EAGER_DECODE_TO:
            runner.call("set_eager", False)

    print("\nWall time per uninstrumented step (host clock, rank 0):")
    for key, rows in walls.items():
        if rows:
            print(f"  {key:22s} " + ", ".join(f"{ms:.1f} ms ({n} tok)" for n, ms in rows[:6]))
    report["walls"] = walls
    if args.prof_out:
        with open(args.prof_out, "w") as f:
            json.dump(report, f, indent=1)


# ---- collective microbenchmark -----------------------------------------------------------

def _comm_worker(rank, args, hidden):
    import torch
    import torch.distributed as dist
    from nanovllm.distributed.ep_comm import NcclEPComm
    from nanovllm.utils.context import set_context
    num_gpus = torch.cuda.device_count()
    torch.cuda.set_device(rank % num_gpus)
    backend = "nccl" if args.ep_comm == "nccl" else "gloo"
    dist.init_process_group(backend, "tcp://localhost:29620", world_size=args.ep, rank=rank)
    cpu_group = dist.new_group(backend="gloo")
    dtype = getattr(torch, args.dtype or "float16")
    max_tokens = max(args.comm_tokens)
    if args.ep_comm == "nccl":
        comm = NcclEPComm(args.ep)
    else:
        from nanovllm.distributed.thunderep import ThunderEP
        comm = ThunderEP(rank, args.ep, cpu_group, max_tokens, max_tokens, hidden, dtype,
                         args.thunderep_chunks, args.thunderep_reduce)
    rows = []
    for phase, is_prefill in (("decode/SM", False), ("prefill/DMA", True)):
        if args.ep_comm == "nccl" and not is_prefill:
            continue                                   # NCCL has one path; report it once
        set_context(is_prefill)
        for T in args.comm_tokens:
            x = torch.randn(T, hidden, dtype=dtype, device="cuda")
            y = torch.randn(args.ep * T, hidden, dtype=dtype, device="cuda")
            res = {}
            for name, fn, arg in (("all-gather", comm.dispatch, x), ("reduce-scatter", comm.combine, y)):
                for _ in range(3):
                    fn(arg)
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iters):
                    fn(arg)
                end.record()
                torch.cuda.synchronize()
                res[name] = start.elapsed_time(end) / args.iters * 1e3
            rows.append((phase, T, T * hidden * x.element_size(), res["all-gather"], res["reduce-scatter"]))
    if rank == 0:
        name = "nccl" if args.ep_comm == "nccl" else f"thunderep (reduce={comm.reduce_on})"
        print(f"[{name}] EP={args.ep}, hidden {hidden}, {dtype}: latency per call (us), shard = T x hidden")
        print(f"  {'path':12s} {'tokens':>7s} {'shard':>10s} {'all-gather':>11s} {'reduce-scatter':>15s}")
        for phase, T, nbytes, ag, rs in rows:
            print(f"  {phase:12s} {T:7d} {nbytes / 1024:8.1f}KB {ag:11.1f} {rs:15.1f}")
    torch.cuda.synchronize()
    dist.barrier(group=cpu_group)
    comm.close()
    dist.destroy_process_group()


def comm(args):
    import torch.multiprocessing as mp
    from transformers import AutoConfig
    hidden = AutoConfig.from_pretrained(os.path.expanduser(args.model)).hidden_size
    mp.spawn(_comm_worker, args=(args, hidden), nprocs=args.ep)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["hf-ref", "check", "margin", "bench", "comm", "profile"])
    p.add_argument("--model", default="~/huggingface/granite-3.1-3b-a800m-instruct")
    p.add_argument("--dtype", default=None, help="float16 on T4; default: the checkpoint's dtype")
    p.add_argument("--ep", type=int, default=1)
    p.add_argument("--ep-comm", default="nccl", choices=["nccl", "thunderep"])
    p.add_argument("--thunderep-reduce", default="gpu", choices=["gpu", "cpu", "auto"])
    p.add_argument("--thunderep-chunks", type=int, default=4)
    p.add_argument("--thunderep-no-overlap", action="store_true",
                   help="prefill: run expert compute after the whole all-gather (A/B for the overlap)")
    p.add_argument("--eager", action="store_true", help="no CUDA graphs")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--num-kvcache-blocks", type=int, default=-1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--num-seqs", type=int, default=24)
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument("--ref", default="ref.json")
    p.add_argument("--out", default="ref.json")
    p.add_argument("--csv", default=None)
    p.add_argument("--save", default=None, help="with check: write the generated tokens here")
    p.add_argument("--cand", default="cand.json")
    p.add_argument("--comm-tokens", type=int, nargs="+", default=[1, 8, 32, 128, 512, 2048, 8192])
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--prof-out", default=None, help="with profile: write the per-step results as JSON")
    args = p.parse_args()
    {"hf-ref": hf_ref, "check": check, "margin": margin, "bench": bench, "comm": comm,
     "profile": profile}[args.mode](args)


if __name__ == "__main__":
    main()
