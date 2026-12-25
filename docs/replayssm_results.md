# ReplaySSM efficiency on Nemotron-H

2026-12-14 · Exported from the working document. Figures are not reproduced in this markdown; see [replayssm_results.pdf](replayssm_results.pdf) for the full version with figures.

## Summary

ReplaySSM makes the Mamba-2 decode step about 2× faster at batch 16 and above. With speculative decoding (4-token window) it is 4–6× faster. The gain comes from writing the SSM state once every B steps instead of every step. The state is still read every step.

All numbers are from a minimal nano-vllm port, running Nemotron-H-4B on an RTX 5070 Ti (sm_120, 16 GB). Nemotron-H-4B has 24 Mamba-2 layers, each with H=112 heads, head dim P=64, state size N=128 and G=8 groups.

**Notation.** B is the buffer length in tokens: how many steps pass between state writes. bytes(B) is the memory one decode step moves, per sequence and per layer, at that buffer length; B* is the length that minimises it. Mamba's input projection is also called B, but here it appears only in B·C and in the ring's contents (x, B, dt).

| Setting | Mamba kernel speed-up | Best buffer length B |
| --- | --- | --- |
| Decode, fp32 state, batch 16–128 | 1.91–1.97× | 16 (flat from 12 to 32) |
| Decode, bf16 state, batch 16–128 | 1.69–1.89× | 16 |
| Decode, batch 1 | 0.95–1.08× (no gain) | — |
| Speculative, window W=4, acceptance 0.7, batch 64, fp32 state | 4.4–4.9× | 28 |
| Speculative, same, bf16 state | 4.9–5.8× | 12–16 |

- **Whole model:** Mamba layers are only part of each decode step, so end-to-end throughput rose 7–9%: 812 to 882 tok/s with fp32 state, 1403 to 1504 tok/s with bf16 state.
- **Accuracy:** next-token agreement with the plain kernel was 98.4–99.2% over 256 teacher-forced steps. Storing the state in bf16 instead gives 96.9%.
- **Costs:** the ring buffer takes memory away from the KV cache, and each flush step costs as much as a plain step. There is no gain at batch 1.
- **CUDA graphs:** all of the numbers above were measured inside CUDA graphs. Graphs are supported, with the constraints in Downsides below.

## How a decode step runs

A normal step reads S but never writes it; only the flush step, once every B steps, writes S back.

> *Figure: decode step without speculation · nano-vllm port of vLLM's output-only ReplaySSM kernels.* Shown in [replayssm_results.pdf](replayssm_results.pdf).

The plan kernel runs once per decode step. The precompute and update kernels run in every Mamba layer, so a step makes 1 + 2 × 24 launches where the plain kernel makes 24.

> *Figure: one ring cycle at B = 16 · each cell is one decode step of one sequence.* Shown in [replayssm_results.pdf](replayssm_results.pdf).

With B = 16, 15 of every 16 steps skip the state write. The flush step does a plain step's traffic plus a small matrix multiply, so it costs about as much as a plain step (685 vs 650 µs at batch 64).

## Precomputed inner products (B·C)

ReplaySSM never rebuilds the state on a normal step. Each buffered token's contribution reduces to an inner product B_j·C_t, which a small kernel computes once per group and the main kernel reads back. This is the "precompute kᵀq" step of the [ReplaySSM blog](https://tridao.me/blog/2026/replayssm/): the blog's k, q and v are Mamba's B, C and x.

```math
y_t = \bar a_t\,(S_0 C_t) + \sum_{j} s_{j,t}\,(B_j \cdot C_t)\,x_j, \qquad s_{j,t} = dt_j\, e^{A\,(\text{pre}_t - \text{pre}_j)}
```

Here pre_t is the running sum of dt up to step t, and ā_t = e^{A·pre_t} is the decay since the checkpoint S₀.

| Route, per head per step with h buffered tokens | FLOPs | Nemotron-H-4B (P = 64, N = 128) |
| --- | --- | --- |
| Outer product: rebuild S, then S·C | 2(h + 1)·P·N | 16,384 (h + 1) |
| Inner product: B·C, then a weighted sum of x | 2(h + 1)·(P + N) | 384 (h + 1), 43× fewer |

- **Shared across heads.** B and C belong to a group, not a head. Nemotron-H-4B has 112 heads in 8 groups, so each B·C value serves 14 heads and is computed 14× less often than it would be per head.
- **Separate kernel.** Computing B·C inside the main kernel would repeat it across every head and head-dim tile and add register pressure, which the blog gives as the reason for a separate launch.
- **Where it lives.** The scratch buffer `bc_pre` is in VRAM, fp32, one value per sequence, group and ring slot: 512 B per sequence at B = 16, reused by every layer. At batch 64 it is 32 KB, small enough that it probably stays in L2 between the two launches (not measured).
- **Flush steps** use the outer-product route once, as the matrix multiply that rebuilds S. The precompute kernel skips flush rows.
- **Speculative decoding** turns B·C into a small matrix (ring plus window, times window). The fused scatter kernel computes it with one matrix multiply.

## Where S and the ring live

Both S and the ring buffer live in GPU VRAM (global memory), and every step reads them from there. Neither sits in a faster memory tier between steps.

> *Figure: memory map of the nano-vllm port · RTX 5070 Ti, 16 GB · every Mamba buffer is allocated on the GPU at startup.* Shown in [replayssm_results.pdf](replayssm_results.pdf).

- **Nothing faster lasts between steps.** Registers and shared memory hold data only while one kernel runs. The 48 MB L2 cache is too small: one layer's state takes 235 MB at batch 64 (fp32), and all layers' rings take 413 MB, so both are evicted before the next step reaches that layer.
- **The saving is in size, not location.** Each step adds 16.8 KB to the ring instead of writing a 3.67 MB state.
- **CPU RAM holds only bookkeeping.** Each step copies 8 bytes per sequence (its slot id) to the GPU. Nothing is offloaded: a preempted sequence gives up its state slot and reruns prefill when it resumes.
- **Untested idea:** a CUDA L2 persistence window could keep part of the ring in L2, but only about one layer's worth fits.

**Data types.** The state is fp32 by default but not always: the `mamba_ssm_dtype` setting also accepts bfloat16. The ring stores the token's x and B in the model's dtype (bf16 for Nemotron-H-4B) and dt in fp32.

| Buffer (all in VRAM) | Shape per layer | dtype | Per sequence, 24 layers |
| --- | --- | --- | --- |
| SSM state S | slots × H × P × N | fp32 by default; bf16 optional | 88 MB fp32, 44 MB bf16 |
| Ring: x | slots × H × B × P | model dtype (bf16) | 5.5 MB at B = 16 |
| Ring: B | slots × G × B × N | model dtype (bf16) | 0.79 MB at B = 16 |
| Ring: dt | slots × H × B | fp32; stored after bias and softplus (the speculative kernels store raw dt) | 0.17 MB at B = 16 |
| Conv state | slots × conv_dim × 3 | model dtype (bf16) | 1.3 MB |
| B·C scratch | rows × G × B, shared by all layers | fp32 | 512 B |
| Cursors | one value per slot | int32 (ring_pos, write_pos), int8 (is_flush) | 9 B |

The kernels convert everything to fp32 for the arithmetic. The one exception is the flush matrix multiply, which takes bf16 operands (x and B times its decay weight); that rounding is the source of the 0.8–1.6% top-1 drift. The ReplaySSM blog uses the same split: fp32 state, bf16 buffers.

## Where the speed-up comes from

The decode step is memory-bound, so its cost is the bytes it moves. A plain step reads the full SSM state and writes it back. ReplaySSM keeps the read but skips the write on all steps except one in B.

The state is S = H·P·N elements per sequence per layer: 3.67 MB in fp32, 1.84 MB in bf16. Each buffered token costs c = 16.8 KB of ring memory: x (14,336 B), B (2,048 B) and dt (448 B).

| Component, per sequence per layer | Plain step | ReplaySSM step (average over a B-step cycle) |
| --- | --- | --- |
| State read | S | S (unchanged: the output needs S₀·C) |
| State write | S | S / B (flush steps only) |
| Ring write | 0 | c (the current token) |
| Ring read | 0 | c·(B−1)/2 (step k reads k buffered tokens) |
| Compute | about 6 FLOP per state element | replay sum each step, plus one matrix multiply per flush |
| Kernel launches | 1 | 3 (planner, B·C precompute, update) |

Adding up the bytes gives the cost per step and the buffer length that minimises it:

```math
\text{bytes}(B) = S\left(1 + \frac{1}{B}\right) + c\,\frac{B-1}{2} + c, \qquad B^{*} = \sqrt{\frac{2S}{c}}
```

B* is 21 for an fp32 state and 15 for bf16. The curve is flat: B=16 moves 4.04 MB per step and B=21 moves 4.03 MB.

Three effects decide how close the measurement gets to this model:

- **The ceiling is 2×.** The state read cannot be skipped, so even a free write halves the bytes at best. B=16 reached 1.97× with an fp32 state.
- **Recomputing is free.** The plain step does about 0.75 FLOP per byte. The GPU becomes compute-bound only above about 49 FLOP per byte (44 TFLOPS / 896 GB/s). A flush rebuilds the state with a 29 MFLOP matrix multiply per sequence (B=16), a few microseconds at batch 64, while moving the state takes about 300 µs.
- **Read-only traffic streams faster.** The plain read-modify-write kernel reached about 684 GB/s. ReplaySSM's non-flush steps reached about 780–810 GB/s. This is why small and mid-size B beat the byte model.

## Measurements without speculative decoding

B=16 is the best of the lengths measured for both state types; with an fp32 state it comes within 2–5% of the 2× ceiling. The table compares the byte model's prediction with the measured kernel speed-up across batch 16, 64 and 128. Each layer's state was rotated through enough copies to keep it out of the 48 MB L2 cache, as in a real model.

| State | B | Predicted | Measured, batch 16–128 | Measured, batch 1 |
| --- | --- | --- | --- | --- |
| fp32 | 4 | 1.59× | 1.67–1.69× | 1.00× |
| fp32 | 16 | 1.82× | 1.91–1.97× | 1.08× |
| fp32 | 64 | 1.72× | 1.54–1.63× | 0.73× |
| bf16 | 4 | 1.58× | 1.58–1.68× | about 0.95× |
| bf16 | 16 | 1.77× | 1.69–1.89× | about 0.95× |
| bf16 | 64 | 1.53× | 1.29–1.41× | 0.75× |

Plain-kernel times per layer were 173, 687 and 1376 µs (fp32) and 81, 329 and 658 µs (bf16) at batch 16, 64 and 128. B=64 falls below the model because the ring tiles grow with B, raising register pressure. Batch 1 is bound by launch latency, not memory: the state should take 4 µs to read, but the plain step took 7–11 µs, and ReplaySSM adds two launches.

**Cost of a step by ring position** (batch 64, fp32, B=16): non-flush steps took 292–331 µs. Ring growth added about 6% by position 14. The flush step took 685 µs, against 650 µs for a plain step. Flushes are 1 step in 16 (6%) but about 13% of the time. The cycle averages about 333 µs, which is the 1.95× above.

**Whole model** (CUDA graphs on, every sequence in one batch):

| State | Concurrent sequences | Plain | ReplaySSM, B=16 | Change |
| --- | --- | --- | --- | --- |
| fp32 | 16 | 812.5 tok/s | 881.6 tok/s | +8.5% |
| bf16 | 32 | 1403 tok/s | 1504 tok/s | +7.2% |

In a profiled batch-32 decode step, the Mamba kernel fell from 330 to 176 µs per call, and the whole step from 23.9 to 19.8 ms. The rest of the step (attention, MLPs, projections) is unchanged, which caps the end-to-end gain.

## Speculative decoding

Speculative decoding raises the gain to 4–6× because the plain kernel gets much more expensive, not because ReplaySSM gets cheaper. To roll back rejected drafts, the plain kernel (vLLM's scheme) writes one full state per window token, so each verify step costs one state read and W state writes. ReplaySSM writes W ring entries instead, and a rollback only moves the ring's write cursor.

The ring follows Megatron-LM's design:

- **W** = 1 + number of drafts: the tokens verified per step.
- **B** = committed tokens the ring can hold, at least W. The physical ring has next_pow2(B + W) slots.
- A sequence flushes on its next step once its write position + 2W exceeds B + W, so every window fits.

> *Figure: speculative verify step · Megatron-LM ReplaySSM kernels in nano-vllm.* Shown in [replayssm_results.pdf](replayssm_results.pdf).

Both kernels launch every step for every row, and each exits early on rows it does not handle. That keeps every step the same fixed sequence of launches, which a CUDA graph needs.

How often a sequence flushes depends on the tokens committed per step, ā = (1 − α^W) / (1 − α), where α is the chance each draft is accepted. A flush comes every m steps:

```math
\text{bytes}(B) = S\left(1 + \frac{1}{m}\right) + c\left(\frac{B-W}{2} + W\right), \qquad m = \frac{B-W}{\bar a} + 1, \qquad B^{*} = W + \sqrt{\frac{2S\bar a}{c}} - \bar a
```

The plain kernel moves (1 + W)·S per step. Flushing on every step (B = W) costs ReplaySSM about 2S, so even that worst case is (1 + W)/2 = 2.5× faster at W = 4. Per committed token, the plain kernel costs (1 + W)/ā · S, which is 2.0S at W = 4 and ā = 2.5: no less than without speculation. With the plain kernel, speculative decoding saves no Mamba bandwidth at all.

> *Figure: bench_replayssm_spec.py on RTX 5070 Ti · 64 verify steps per CUDA graph, one Mamba layer, fixed random acceptance draws · GPU shared with other desktop apps.* Shown in [replayssm_results.pdf](replayssm_results.pdf).

The GPU was shared with other desktop apps during this sweep, and the plain kernel's time varied from 2.2 to 3.0 ms between runs, so compare ratios within the chart, not absolute times. The bf16 dip at B=20 is probably noise. Measured speed-ups beat the byte model (2.48×, 3.92× and 4.28× predicted at B = 4, 12 and 28), partly because the plain kernel's many writes reached only 400–530 GB/s here.

## Parameters to tune

Buffer length is the parameter that matters most; the others decide whether ReplaySSM is on and how close each kernel gets to full memory bandwidth.

| Parameter | What it trades | Heuristic | Evidence |
| --- | --- | --- | --- |
| Buffer length B, no speculation | state write per step (S/B) against ring read (grows with B) | B* = sqrt(2S/c): 21 for fp32 state, 15 for bf16. Use 16. | 16 was best measured; flat from 12 to 32; B=64 lost 15–30% |
| Buffer length B, speculative | same, with W tokens per step and ā committed | B = 2^k − W, the power of two nearest W + sqrt(2Sā/c) − ā | W=4, α=0.7: heuristic 28; measured best 28 (fp32), 16 (bf16) |
| State dtype | state bytes against accuracy | bf16 halves the state, so both kernels run faster, but the relative gain shrinks because the ring does not | plain bf16 state: 96.9% top-1 agreement |
| Launch config (rows per program, warps, state tile, pipeline stages) | parallelism against registers | keep an offline table per GPU and B; never autotune live, since a flush overwrites the state in place | at B=28, the alternatives tried moved time by 5% or less |
| Minimum batch | launch overhead against bytes saved | off below a measured threshold | no gain at batch 1, full gain at batch 16 |
| Ring memory | KV cache capacity against speed | 24 layers × ring slots × 16.8 KB per sequence; keep enough KV blocks for the target batch | rings cut KV blocks from 103 to 53 in one run |

The [ReplaySSM blog](https://tridao.me/blog/2026/replayssm/) also found a bell-shaped curve over buffer lengths 4–32: 8 was best for Nemotron-3 and 16 for Qwen3.5, at batch 256 on datacenter GPUs. It explains that long buffers make each step read more and can turn the kernel compute-bound, which the byte model above ignores. On the RTX 5070 Ti, 16 measured best for Nemotron-H-4B, so measure B per model and GPU.

In code, the buffer-length rule is:

```python
def replay_buffer_len(W, alpha, H, P, N, G, state_bytes, act_bytes, B_max=64):
    a = W if alpha >= 1 else (1 - alpha**W) / (1 - alpha)   # tokens committed per step
    S = H * P * N * state_bytes                               # state bytes per sequence per layer
    c = (H * P + G * N) * act_bytes + 4 * H                   # ring bytes per token
    def bytes_per_tok(B):
        m = (B - W) / a + 1                                   # steps per flush
        return (S * (1 + 1 / m) + c * ((B - W) / 2 + W)) / a
    target = W + max(0.0, math.sqrt(2 * S * a / c) - a)
    lo = 1 << int(math.floor(math.log2(target + W)))         # ring is a power of two
    cands = [r - W for r in (lo, 2 * lo) if r - W >= W]      # fill it: B = ring - W
    return min(min(cands or [W], key=bytes_per_tok), B_max)
```

Without speculation (W = 1), the nano-vllm ring is exactly B slots long, with no power-of-two rounding, so B = 16 can be used directly. The tuning hooks are `replayssm_launch_config` and `replayssm_spec_launch_config`, or the `launch=` argument of the update functions. Megatron's spec table picks its Blackwell settings only on compute capability 10 (B200), so the RTX 5070 Ti (capability 12) gets the non-Blackwell settings.

## Downsides and costs

The main costs are memory taken from the KV cache, slow flush steps, and extra state to manage. CUDA graphs work: every number in this document was measured with the kernels captured in CUDA graphs, and the vLLM and Megatron-LM versions support them too.

- **Memory.** Each sequence keeps a ring per Mamba layer: 24 × 16 slots × 16.8 KB = 6.4 MB at B = 16. In one run the rings took 210 MB, KV blocks fell from 103 to 53, and only 17 of 32 sequences fit at once. Throughput then fell below the plain kernel (919 vs 1078 tok/s) until both runs held the same batch.
- **Flush steps.** A flush step costs as much as a plain step (685 vs 650 µs). If many sequences flush on the same step, that step runs at plain speed, which adds latency jitter. Sequences that join at different times flush at different steps; deliberate staggering is untested.
- **Small batches.** ReplaySSM needs 3 launches per step against 1. At batch 1 the step is launch-bound, and the gain is gone.
- **Accuracy.** Next-token agreement with the plain kernel was 98.4–99.2% over 256 steps, with mean KL divergence 6–8 × 10⁻⁴. The error does not grow with B: it comes from bf16 rounding inside the flush matrix multiply.
- **State bookkeeping.** Ring cursors must be reset after prefill and kept consistent on preemption. The full state exists only right after a flush, so prefix caching is disabled in the nano-vllm port.
- **CUDA graph constraints.**
    - B, W, the ring length and the tile sizes are compile-time constants. Changing any of them means recompiling the kernels and recapturing the graphs, so B cannot follow acceptance from step to step.
    - Which rows flush is decided on the GPU, so each step launches both the normal and the flush kernel; rows a kernel does not handle exit early. This early-exit cost is paid every step.
    - The cursor update (planner or commit) must run every step. Megatron runs its commit outside the graph, as one small eager launch.
    - Padded rows need a dummy state slot (nano-vllm) or slot −1 (Megatron) so they never touch a real sequence's state.
- **Speculative comparison.** The 4–6× is measured against the vLLM scheme of writing W states per step. A plain kernel that instead re-runs the accepted prefix after verification would cost about 3S per step and narrow the gap.

## Reproducing and open measurements

The code is on the `replayssm` branch of this repository. Run from the repository root in the WSL venv, with other GPU apps closed:

| What | Command |
| --- | --- |
| Correctness (39 tests against a reference recurrence) | `python -m pytest tests/test_mamba_ops.py` |
| Kernel sweep, no speculation | `python bench_replayssm.py --batch 1,16,64,128 --buffer-len 4,8,16,32,64` |
| Cost by ring position | `python bench_replayssm.py --mode perpos --batch 64 --buffer-len 16` |
| Kernel sweep, speculative | `python bench_replayssm_spec.py --batch 16,64 --window 2,4,8 --alpha 0.6,0.8 --buffer-len 4,8,12,16,24,28,32,48,60 --csv spec.csv` |
| Launch-config search | add `--sweep-launch` to either benchmark |
| Whole model | `python bench_nemotron.py --bench`, then again with `--replayssm --buffer-len 16` |
| Accuracy | `python compare_replayssm.py` |

Still unmeasured:

- A clean rerun of the speculative sweep and the fine B sweep (both ran on a GPU 80–90% busy with other apps).
- The batch size where ReplaySSM starts to pay (between 1 and 16).
- The largest useful B and the best launch configs for the speculative kernels on this GPU.
- Speculative runs at batch 1–16 and windows 2 and 8.
- Speculative decoding end to end: draft model, verify scheduling and KV rollback are not built; only the Mamba kernels are tested.
- Tail latency when many sequences flush on the same step.

B* depends only on the model's shape, so it carries to other GPUs. Launch tables and the largest useful B must be measured per GPU.
