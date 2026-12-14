"""End-to-end Nemotron-H run: sanity sample, consistency check, and decode throughput.

  python bench_nemotron.py --sample                         # chat answer, baseline decode
  python bench_nemotron.py --sample --replayssm             # same with ReplaySSM
  python bench_nemotron.py --check --replayssm              # prefill vs decode token agreement
  python bench_nemotron.py --bench --replayssm --buffer-len 16 --num-seqs 64

Run one engine per process: nano-vllm owns the process group for its lifetime.
"""

import argparse
import json
import os
import time
from random import randint, seed

from nanovllm import LLM, SamplingParams

GREEDY = 1e-6  # nano-vllm rejects temperature 0; this is argmax in practice


def build_llm(args):
    return LLM(
        os.path.expanduser(args.model),
        enforce_eager=args.eager,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        mamba_ssm_dtype=args.state_dtype,
        use_replayssm=args.replayssm,
        replayssm_buffer_len=args.buffer_len,
    )


def sample(llm, args):
    prompts = ["Explain in three sentences why the sky is blue.", "List the prime numbers below 30."]
    prompts = [
        llm.tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=GREEDY, max_tokens=args.output_len), use_tqdm=False)
    for p, o in zip(prompts, outs):
        print(f"\n--- prompt: {p!r}\n--- completion: {o['text']!r}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump([o["token_ids"] for o in outs], f)
        print(f"token ids written to {args.out}")


def check(llm, args):
    """Greedy-decode N tokens, then re-prefill the prompt plus the first k of them. The
    next token from the fresh prefill (chunked SSD scan) must match the one decode
    produced (per-token kernel), for several k spread across ring cycles."""
    seed(0)
    prompt = [randint(100, 20000) for _ in range(200)]
    n = args.output_len
    gen = llm.generate([prompt], SamplingParams(temperature=GREEDY, max_tokens=n, ignore_eos=True), use_tqdm=False)[0]["token_ids"]
    ks = sorted({1, 2, args.buffer_len - 1, args.buffer_len, args.buffer_len + 1, n // 2, n - 1} & set(range(1, n)))
    probes = [prompt + gen[:k] for k in ks]
    nxt = llm.generate(probes, SamplingParams(temperature=GREEDY, max_tokens=1, ignore_eos=True), use_tqdm=False)
    agree = 0
    for k, o in zip(ks, nxt):
        ok = o["token_ids"][0] == gen[k]
        agree += ok
        print(f"  k={k:4d}: decode={gen[k]:6d} prefill={o['token_ids'][0]:6d} {'ok' if ok else 'MISMATCH'}")
    print(f"prefill/decode agreement: {agree}/{len(ks)} (bf16 near-ties can flip a token)")


def bench(llm, args):
    seed(0)
    prompts = [[randint(0, 20000) for _ in range(args.input_len)] for _ in range(args.num_seqs)]
    sp = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.output_len)
    # The rings and the SSM state share GPU memory with the KV cache: when blocks run
    # short, sequences run in waves and throughput stops comparing like for like.
    bm = llm.scheduler.block_manager
    blocks_per_seq = -(-(args.input_len + args.output_len) // bm.block_size)
    fits = min(len(bm.blocks) // blocks_per_seq, len(bm.free_state_slots))
    print(f"KV blocks {len(bm.blocks)}, state slots {len(bm.free_state_slots)}: {fits} sequences fit at once")
    if fits < args.num_seqs:
        print(f"WARNING: only {fits} of {args.num_seqs} sequences fit at once; the run is memory-bound, "
              f"not a kernel comparison. Lower --num-seqs or use --state-dtype bfloat16.")
    llm.generate([[1, 2, 3]], SamplingParams(max_tokens=4), use_tqdm=False)  # warm up
    t = time.perf_counter()
    llm.generate(prompts, sp, use_tqdm=False)
    t = time.perf_counter() - t
    total = args.num_seqs * args.output_len
    mode = f"replayssm L={args.buffer_len}" if args.replayssm else "baseline"
    print(f"[{mode}, state={args.state_dtype}] {args.num_seqs} seqs x {args.input_len} in / {args.output_len} out: "
          f"runtime {t:.2f}s, {args.num_seqs / t:.2f} req/s, {total / t:.1f} output tok/s, "
          f"{args.num_seqs * (args.input_len + args.output_len) / t:.1f} total tok/s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="~/huggingface/Nemotron-H-4B-Instruct-128K")
    p.add_argument("--replayssm", action="store_true")
    p.add_argument("--buffer-len", type=int, default=16)
    p.add_argument("--state-dtype", default="float32")
    p.add_argument("--eager", action="store_true", help="no CUDA graphs")
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--max-num-batched-tokens", type=int, default=4096)
    p.add_argument("--num-seqs", type=int, default=32)
    p.add_argument("--input-len", type=int, default=128)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--out", default=None, help="with --sample: write token ids here (to diff modes)")
    args = p.parse_args()
    if not (args.sample or args.check or args.bench):
        args.sample = True
    llm = build_llm(args)
    if args.sample:
        sample(llm, args)
    if args.check:
        check(llm, args)
    if args.bench:
        bench(llm, args)


if __name__ == "__main__":
    main()
