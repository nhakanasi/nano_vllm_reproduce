"""Accuracy of ReplaySSM vs baseline decode, measured on logits with teacher forcing.

Both decode modes consume the same token stream (a chat prompt and a greedy
continuation), so any difference in logits comes from the decode kernels alone.
Reports per-step top-1 agreement, KL(baseline || mode), and max |logit diff| for:
  baseline-again  the noise floor (should be 0 if decode is deterministic)
  replay L=...    each buffer length given
  bf16-state      baseline with a bf16 SSM state, a familiar yardstick for "small" drift

  python compare_replayssm.py --buffer-len 1,4,16,64 --steps 256
"""

import argparse
import os

import torch
import torch.nn.functional as F

from nanovllm import LLM, SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.mamba.replayssm import ReplaySSMBuffers
from nanovllm.utils.context import reset_context


def teacher_forced_logits(llm, prompt, forced, replay, ssm_state_view=None):
    """Prefill `prompt`, then decode `forced` one token at a time; return logits per step."""
    runner, bm = llm.model_runner, llm.scheduler.block_manager
    for m in runner.mixers:
        m.replay = replay
        if ssm_state_view is not None:
            m.ssm_state = ssm_state_view[runner.mixers.index(m)]
    seq = Sequence(prompt, SamplingParams(max_tokens=len(forced) + 1))
    bm.allocate(seq, 0)
    seq.num_scheduled_tokens = len(prompt)
    out = []
    with torch.inference_mode():
        input_ids, positions = runner.prepare_prefill([seq])
        out.append(runner.run_model(input_ids, positions, True).float())
        reset_context()
        seq.num_cached_tokens = len(prompt)
        for tok in forced:
            seq.append_token(tok)
            bm.may_append(seq)
            input_ids, positions = runner.prepare_decode([seq])
            out.append(runner.run_model(input_ids, positions, False).float())
            reset_context()
            seq.num_cached_tokens += 1
    bm.deallocate(seq)
    return torch.cat(out)  # (1 + len(forced), vocab)


def report(name, ref, got, L=None):
    top1 = (ref.argmax(-1) == got.argmax(-1)).float()
    kl = F.kl_div(got.log_softmax(-1), ref.log_softmax(-1), log_target=True, reduction="none").sum(-1)
    diff = (ref - got).abs().amax(-1)
    line = (f"{name:16s} top1 agree {top1.mean() * 100:6.2f}%   KL mean {kl.mean():.2e} max {kl.max():.2e}   "
            f"max|dlogit| mean {diff.mean():.3f} max {diff.max():.3f}")
    if L and L > 1:  # error just before each flush (largest ring) vs right after it
        steps = torch.arange(1, ref.shape[0], device=ref.device)  # decode steps; row 0 is prefill
        pos = (steps - 1) % L
        line += f"   KL@pos0 {kl[1:][pos == 0].mean():.2e} KL@pos{L - 2} {kl[1:][pos == L - 2].mean():.2e}"
    print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="~/huggingface/Nemotron-H-4B-Instruct-128K")
    p.add_argument("--buffer-len", default="1,4,16,64")
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--prompt", default="Write a short story about a lighthouse keeper who finds a message in a bottle.")
    args = p.parse_args()
    lens = [int(v) for v in args.buffer_len.split(",")]

    # One engine with the largest ring; each ReplaySSMBuffers below views a prefix of it.
    llm = LLM(os.path.expanduser(args.model), enforce_eager=True, max_num_seqs=2, max_model_len=2048,
              max_num_batched_tokens=2048, use_replayssm=True, replayssm_buffer_len=max(lens))
    runner = llm.model_runner
    prompt = llm.tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=False,
                                               add_generation_prompt=True)
    prompt = llm.tokenizer.encode(prompt)
    forced = llm.generate([prompt], SamplingParams(temperature=1e-6, max_tokens=args.steps, ignore_eos=True),
                          use_tqdm=False)[0]["token_ids"]
    print(f"prompt {len(prompt)} tokens, {len(forced)} forced decode steps")

    ref = teacher_forced_logits(llm, prompt, forced, None)
    report("baseline-again", ref, teacher_forced_logits(llm, prompt, forced, None))
    full = runner.replay
    for L in lens:
        buf = ReplaySSMBuffers(L, full.ring_pos, full.write_pos, full.is_flush, full.bc_pre[:, :, :L].contiguous())
        saved = [(m.x_cache, m.dt_cache, m.B_cache) for m in runner.mixers]
        for m in runner.mixers:
            m.x_cache, m.dt_cache, m.B_cache = (m.x_cache[:, :, :L].contiguous(), m.dt_cache[:, :, :L].contiguous(),
                                                m.B_cache[:, :, :L].contiguous())
        buf.ring_pos.zero_()
        report(f"replay L={L}", ref, teacher_forced_logits(llm, prompt, forced, buf), L)
        for m, (x, d, b) in zip(runner.mixers, saved):
            m.x_cache, m.dt_cache, m.B_cache = x, d, b
    bf16_state = runner.ssm_state.to(torch.bfloat16)
    report("bf16-state", ref, teacher_forced_logits(llm, prompt, forced, None, bf16_state))


if __name__ == "__main__":
    main()
