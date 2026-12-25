# ThunderEP in nano-vllm: performance on 2×T4

2026-12-25 · Results of the `thunderep` branch. [thunderep_results.pdf](thunderep_results.pdf) is the earlier working version of this report, with the end-to-end chart of the first benchmark; this markdown adds the step profile, the compute fixes and the overlap test.

## Summary

On 2×T4 (PCIe, no peer-to-peer), expert parallelism (EP) serves Granite-3.1-3B-A800M 1.65–1.81× faster than one GPU. Our from-scratch ThunderEP transport (arXiv 2609.40093) is 0.7–1.1% faster than NCCL end to end, with token-identical outputs.

- **Final throughput (64 requests, 256 in / 256 out):** 284 tok/s on one GPU, 509 tok/s with EP over NCCL, 513 tok/s with EP over ThunderEP.
- **No large ThunderEP win at N=2 is expected.** A ring all-gather moves 2(N−1)·S per GPU and ThunderEP's single host-staged step moves N·S; at N=2 both are 2S. The paper's gain needs 4 or more GPUs ([What 2 GPUs cannot test](#what-2-gpus-cannot-test)).
- **A step profile showed compute, not communication, was the bottleneck.** The Triton MoE GEMM ran at 0.85 TFLOP/s (cuBLAS reaches about 43 TFLOP/s on the same GPU), prefill attention ran on SDPA's fp32 math path, and the MoE top-k sum was slow. Three rounds of fixes made the prefill-heavy benchmark 5.1–5.3× faster for every config ([Step profile and compute fixes](#step-profile-and-compute-fixes)).
- **Before the fixes, EP communication time was mostly one GPU waiting for the other** (uneven expert load). After them it is real transfer, 32–38% of an EP prefill step.
- **Prefill compute overlap (paper 4.5) is built and hides most of that transfer** (exposed EP communication 438 ms to 112 ms per step), **but it made prefill 52% slower.** Expert compute split into chunks becomes host-bound with the current per-expert cuBLAS path. Overlap is off by default until the MoE kernel has no host sync ([details](#prefill-overlap-it-hides-the-transfers-but-chunked-expert-compute-costs-more)).

## Setup

| Item | Value |
| --- | --- |
| GPUs | 2× Tesla T4 16 GB, PCIe; `can_device_access_peer` = False; NCCL picks "SHM/direct" |
| Host staging | `/dev/shm` 14 GB |
| Model | ibm-granite/granite-3.1-3b-a800m-instruct: 32 layers, hidden 1536, 40 experts, top-8, expert intermediate 512 |
| Precision | fp16 (T4 has no bf16) |
| Engine | nano-vllm, this branch; CUDA graphs for decode; max_num_seqs 64; max_num_batched_tokens 8192 |
| Configs | 1 GPU, no EP · EP=2 over NCCL · EP=2 over ThunderEP (GPU reduce, 4 chunks), with and without prefill overlap |
| Workloads | 24 requests × 1024 in / 32 out (prefill-heavy) · 64 requests × 256 in / 256 out (decode-heavy) |

EP here means data-parallel attention plus expert parallelism, the same layout as vLLM's all-gather / reduce-scatter backend. Each rank runs its own sequences and holds 20 of the 40 experts. Dispatch is an all-gather of tokens and combine is a reduce-scatter of expert outputs.

## What was built

ThunderEP is a drop-in replacement for the two EP collectives, switched on with `ep_comm="thunderep"`; everything else in the engine stays the same. Code is in `nanovllm/distributed/thunderep.py`, with comments that cite paper sections.

- **Single-step exchange through pinned host memory.** Each rank writes its shard once into a shared, pinned host buffer, and every other rank reads it from there. Layout: `data[2][N][N][cap]`, two buffers alternating by round.
- **One completion flag per sender,** kept apart from the data. The flag value is `round · C + chunks done`, so a receiver can consume chunk by chunk. A sender reuses a buffer only after the receivers ack round r−2.
- **Prefill uses DMA.** Copy engines move the data in C chunks, with uploads and downloads on separate streams. One-block Triton kernels on those streams wait on and publish flags. The round number is tracked on the host.
- **Decode uses SM kernels.** Triton kernels copy through host-mapped memory. They read the round number from device memory, so captured CUDA graphs stay valid without host updates.
- **Prefill compute overlap (optional, `thunderep_overlap`, off by default).** The MoE layer hands its expert function to the backend (`comm.moe(x, experts)`). ThunderEP computes local tokens first, then each remote chunk as it lands, and uploads each chunk's output as soon as it is computed.
- **Combine reduce, selectable:** `gpu` (download all partials, sum on GPU), `cpu` (a host thread sums partials in host memory), or `auto`, which times one upload against one CPU sum at start-up and picks the faster.

Engine changes that support EP:

- Per-rank KV block managers and scheduling to the least-loaded rank.
- Every rank padded to the same token count each step, with dummy rows.
- A fused-MoE layer that skips remote experts: a Triton grouped GEMM (decode, CUDA-graph safe) and a per-expert cuBLAS path (large eager batches, i.e. prefill).
- A Granite-MoE model.
- A step profiler: `bench_ep.py profile` records GPU time per model region on every rank (`nanovllm/utils/profiling.py`, off by default).

Tests cover the transport (DMA, SM eager, SM under CUDA-graph replay, N=2 and N=4) and both MoE paths against a reference loop.

## Differences from the paper

The transport protocol follows the paper. The main differences are an overlap that does not pay off yet with this MoE kernel, an added CPU-reduce option, and a 2-GPU testbed that removes the algorithmic gain.

| Aspect | Paper | This implementation | Effect |
| --- | --- | --- | --- |
| Prefill compute overlap | DMA runs while SMs compute: expert compute on each sender's tokens starts once that sender's data lands (separate streams, CUDA events) | Built, at chunk granularity: local tokens first, then each remote chunk as it lands; each chunk's output is uploaded right away. Off by default | Hides about 75% of EP communication, but chunked expert compute is host-bound here, so prefill is 52% slower. The paper's 1.20× needs an expert kernel without host syncs |
| Testbed | 6× RTX 4090 / 5090; single-step gain 1.26× at N=4, 1.58× at N=6 | 2× T4 (N=2) | Ring and single-step move the same 2S per GPU, so no gain is possible |
| Combine reduction | Partial CPU reduction considered and rejected (host DRAM bandwidth too low) | Added `cpu` / `auto` options with start-up calibration; default `gpu` | Calibration picked GPU on T4, matching the paper; the option exists for other hosts |
| Host-side control | One polling thread per remote sender | Flags waited on and published by one-block Triton kernels on the copy streams | About 80 µs fixed cost per control kernel, which dominates small messages |
| Path choice | DMA in prefill, SM in decode | Same, keyed on the prefill flag | On T4 the SM path matches NCCL up to 8192 tokens, so choosing by message size would beat choosing by phase |
| Chunk count C | A trade-off; no number given | Fixed at 4 | Measured: C=4 is 25–29% faster than C=1 for all-gather from 2048 tokens, and C=1 is faster below 512 tokens |
| Decode | SM copies, round number on device, graph-safe, no overlap | Same | — |
| Integration | Inside vLLM | Inside nano-vllm; Triton plus ctypes `cudart`; `fence.sc.sys` via inline PTX | Same protocol; Triton forced one structural workaround (below) |

The Triton workaround: Triton 3.6 would not compile a spin loop inside a nested helper. So in each kernel, program 0 polls the host flag and the other programs poll a device word that program 0 sets.

The paper's headline numbers are not fully consistent. The abstract quotes 2.00× dispatch and 1.53× combine speedups over NCCL, while its per-size averages are 2.30×/2.65× and 1.91×/2.14×. It does not say how the headline figures were derived.

### Why prefill overlap came last

- The first goal was a correct, drop-in transport with the same `dispatch`/`combine` interface as NCCL, so the two could be compared transport against transport.
- Overlap breaks that interface: the MoE layer must split gathered tokens by sender, route and run experts per slice as each flag lands, and sequence compute and copy streams with events. It is a change to the MoE layer, not a transport option.
- At N=2 the two directions conflict at slice granularity: computing local tokens first hides the download, while hiding the upload needs remote-token outputs early. Splitting the remote slice into chunks and uploading each chunk's output as soon as it is computed hides both, at the cost of more, smaller expert calls.
- Before the compute fixes, transfer was about 1–2% of a prefill step, so overlap could gain at most a few percent. After them transfer is 32–38% of a step, so it was built and tested (see [the overlap results](#prefill-overlap-it-hides-the-transfers-but-chunked-expert-compute-costs-more)).

## Accuracy

First benchmark (before the compute fixes): ThunderEP and NCCL produce identical greedy tokens on all 8 prompts, so the transport adds no error. Both EP configs match the Hugging Face fp16 reference on 6 of 8 prompts, as does the 1-GPU engine.

| Config | Tokens matching HF before first difference (8 prompts, 64 max) | Prompts fully identical |
| --- | --- | --- |
| 1 GPU, no EP | 64, 64, 51, 64, 64, 24, 10, 64 | 6 / 8 |
| EP=2, NCCL | 64, 64, 51, 64, 64, 36, 31, 64 | 6 / 8 |
| EP=2, ThunderEP | 64, 64, 51, 64, 64, 36, 31, 64 | 6 / 8 |

The prompt with 51 tokens hit end-of-sequence early and matches fully. Every divergence is a near-tie: the largest Hugging Face logit gap at a first difference is 0.484. EP and 1-GPU differ on prompts 6 and 7 because the cross-rank sum adds the top-8 expert outputs in a different order in fp16.

## Collective microbenchmarks

Latency per call in µs, EP=2 on 2×T4, hidden 1536, fp16 (`bench_ep.py comm`). Shard = tokens × 1536 × 2 bytes.

| Tokens per rank (shard) | NCCL all-gather | SM all-gather | DMA all-gather | NCCL reduce-scatter | SM reduce-scatter | DMA reduce-scatter |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (3 KB) | 71 | 103 | 889 | 134 | 95 | 963 |
| 32 (96 KB) | 104 | 89 | 728 | 76 | 94 | 866 |
| 512 (1.5 MB) | 365 | 296 | 717 | 317 | 335 | 870 |
| 2048 (6 MB) | 1105 | 1070 | 853 | 1098 | 1168 | 1449 |
| 8192 (24 MB) | 4141 | 4209 | 3180 | 4131 | 4200 | 5468 |

- The SM path tracks NCCL at every size: within 40 µs at 1–32 tokens, and within 20% (mostly under 6%) from 512 tokens up.
- DMA costs 0.7–0.9 ms even for one token: a fixed control cost.
- At 8192 tokens DMA all-gather beats NCCL by 23%, but DMA reduce-scatter is 32% slower, because it sums the downloaded partials in a separate pass.
- Timing a collective alone cannot show DMA's main benefit: SMs left free for overlapping compute.

## End-to-end results (first benchmark)

EP=2 cuts runtime by 1.69–1.75× on both workloads. ThunderEP is within 1% of NCCL: prefill about 1% slower, decode identical.

| Workload | Config | Runtime (s) | Output tok/s | Mean TTFT (s) | Mean TPOT (ms) | Prefill time (s) | Speedup vs 1 GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 24 × 1024 in / 32 out | 1 GPU, no EP | 45.24 | 17.0 | 27.27 | 579.8 | 40.86 | 1.00× |
| 24 × 1024 in / 32 out | EP=2, NCCL | 26.60 | 28.9 | 18.68 | 255.4 | 24.04 | 1.70× |
| 24 × 1024 in / 32 out | EP=2, ThunderEP | 26.83 | 28.6 | 18.87 | 257.0 | 24.28 | 1.69× |
| 64 × 256 in / 256 out | 1 GPU, no EP | 76.47 | 214.3 | 18.81 | 226.1 | 25.06 | 1.00× |
| 64 × 256 in / 256 out | EP=2, NCCL | 43.75 | 374.5 | 14.84 | 113.4 | 14.84 | 1.75× |
| 64 × 256 in / 256 out | EP=2, ThunderEP | 43.90 | 373.2 | 15.00 | 113.4 | 15.00 | 1.74× |

- **TTFT is mostly queueing.** All requests are submitted at once, so later requests wait behind earlier prefills. Compare TTFT across configs, not as an absolute latency.
- **Decode is untouched by the transport.** Decode time is 28.903 s with NCCL and 28.900 s with ThunderEP.
- **Prefill paid about 1% for DMA.** Without compute overlap, the DMA path's fixed control cost is pure overhead.

## Step profile and compute fixes

`bench_ep.py profile` times each model region with CUDA events on every rank: GPU time on the compute stream, including idle gaps, so a region that waits for the other GPU or for the host shows that wait. It also lists the top kernels from `torch.profiler`. Prefill steps carry 8192 tokens per GPU (64 requests × 1024 tokens); decode is profiled eagerly because CUDA graphs hide the regions.

### What was falling behind (first profile)

| Prefill step, 8192 tokens per GPU | 1 GPU | EP=2, NCCL |
| --- | --- | --- |
| Step time | 13.6 s | 15.9 s (per GPU, for twice the tokens) |
| MoE expert GEMMs (Triton) | 11.7 s (86%) | dominant |
| Attention core | 1.61 s | similar |
| EP combine | — | 2.08–2.38 s: 65 ms per call against a 4.1 ms microbenchmark |
| EP dispatch | — | 141 ms: 4.4 ms per call, matching the microbenchmark |

- **The Triton MoE GEMM was the bottleneck.** It ran at about 0.85 TFLOP/s in prefill, while cuBLAS reaches about 43 TFLOP/s on dense layers of the same GPU.
- **Prefill attention ran on SDPA's fp32 math path.** On T4 the fused fp16 kernel refuses `enable_gqa=True` and 3-D inputs, and PyTorch silently falls back to `volta_sgemm` plus a float softmax.
- **Communication was mostly waiting.** Combine took 15× its transfer time because the two GPUs' expert loads differ every layer.
- **Decode was dominated by the Triton MoE kernel:** 86 of 117 ms of kernel time per step.

### Fixes, one Kaggle run each

| Run | Change |
| --- | --- |
| v2 | Per-expert cuBLAS GEMMs for large eager batches (prefill); Triton stays for decode and CUDA graphs. Expand KV heads instead of `enable_gqa`. |
| v3 | Pass 4-D inputs to SDPA so it uses the fused fp16 kernel (verified: max diff 0.001 against an fp32 reference). Replace the `index_add_` top-k sum (fp32 atomics, nondeterministic, 430 ms per step) with a deterministic scatter-then-sum. |
| v4 | Replace scatter-then-sum (still 506 ms per 1-GPU step: six passes over a T·k × H buffer) with one `embedding_bag` gather-reduce: 68 ms. Prefill compute overlap tested (next section). |

### Results after the fixes (v4)

Same benchmark as above, on one Kaggle 2×T4 machine. Each Kaggle run can land on a different machine, so compare configs within a run; this machine's PCIe is slower than the first run's (SM all-gather of 24 MB: 7.9 ms against 4.2 ms).

| Workload | Config | Runtime (s) | Output tok/s | Mean TPOT (ms) | Prefill time (s) | Runtime before fixes (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 24 × 1024 in / 32 out | 1 GPU, no EP | 8.47 | 90.7 | 194.5 | 3.52 | 45.24 |
| 24 × 1024 in / 32 out | EP=2, NCCL | 5.20 | 147.6 | 103.6 | 2.48 | 26.60 |
| 24 × 1024 in / 32 out | EP=2, ThunderEP | 5.15 | 149.3 | 102.4 | 2.46 | 26.83 |
| 24 × 1024 in / 32 out | EP=2, ThunderEP + overlap | 6.45 | 119.1 | 118.7 | 3.74 | — |
| 64 × 256 in / 256 out | 1 GPU, no EP | 57.74 | 283.8 | 219.2 | 2.36 | 76.47 |
| 64 × 256 in / 256 out | EP=2, NCCL | 32.18 | 509.2 | 119.5 | 1.72 | 43.75 |
| 64 × 256 in / 256 out | EP=2, ThunderEP | 31.94 | 513.0 | 118.5 | 1.72 | 43.90 |
| 64 × 256 in / 256 out | EP=2, ThunderEP + overlap | 32.83 | 499.1 | 119.2 | 2.43 | — |

- **The prefill-heavy run is 5.1–5.3× faster than before the fixes** for every config, and the decode-heavy run 1.3–1.4×; decode itself did not change.
- **EP=2 is 1.65× faster than one GPU** on the prefill-heavy run and 1.81× on the decode-heavy run.
- **ThunderEP without overlap is now 0.7–1.1% faster than NCCL** on both workloads, from slightly faster DMA prefill collectives at 8192 tokens.
- **Accuracy:** ThunderEP without overlap is token-identical to NCCL (v3). With overlap, one prompt diverges from NCCL at a near-tie (logit gap 0.023), because the experts run on different batch splits and cuBLAS rounds differently. The `embedding_bag` sum also moved a few near-ties against Hugging Face; all divergences have a logit gap of 0.5 or less.

Prefill step after the fixes, 8192 tokens per GPU, GPU ms per region:

| Region | 1 GPU | EP=2 NCCL, rank 0 / 1 | EP=2 ThunderEP, rank 0 / 1 | ThunderEP + overlap, rank 0 / 1 |
| --- | --- | --- | --- | --- |
| MoE expert GEMMs | 536 | 421 / 385 | 416 / 385 | 1074 / 1041 |
| MoE align (sort, gather, host sync) | 76 | 78 / 76 | 78 / 75 | 260 / 252 |
| MoE top-k sum | 68 | 104 / 92 | 102 / 92 | 125 / 120 |
| EP dispatch | — | 209 / 239 | 166 / 201 | under 16 (mostly hidden) |
| EP combine | — | 256 / 308 | 272 / 310 | 112 / 171 |
| Attention core | 144 | 128 / 113 | 123 / 112 | 105 / 98 |
| Step total | 1031 | 1392 | 1349 | 1904 |

- **The bottleneck moved.** MoE GEMMs fell from 86% of a 1-GPU step to 52%, attention from 1.6 s to 144 ms, and the step from 13.6 s to 1.03 s.
- **EP communication is now real transfer, not waiting.** ThunderEP combine costs 8.5 ms per call against a 7.9 ms microbenchmark on this machine, and dispatch 5.2 ms against 5.7 ms. Communication is 32–38% of an EP prefill step, so overlap now has something to hide.
- **Decode is unchanged:** about 133–140 ms per step with CUDA graphs on EP=2 and 250 ms on one GPU, still dominated by the Triton MoE kernel (96 of 160 ms).

### Prefill overlap: it hides the transfers, but chunked expert compute costs more

The overlap works as designed. Exposed EP communication fell from 438 ms to 112 ms per step on rank 0, and from 511 ms to 171 ms on rank 1. The dispatch disappears almost completely behind the local tokens' expert compute.

Expert compute grew by more than the overlap saved: GEMM regions went from 416 ms to 1074 ms and align from 78 ms to 260 ms, so prefill got 52% slower. The GPU work did not grow: the two main cuBLAS GEMM kernels took about 320 ms with overlap and 350 ms without. The GPU sat idle waiting for the host:

- The cuBLAS path needs each expert's row count on the host, which is one GPU-to-host sync per call.
- It launches about 40 small GEMMs per call (2 per local expert) plus the activations.
- With 4 chunks plus the local tokens, every layer makes 5 such calls instead of 1. Each extra call costs about 6–7 ms, while the GPU finishes its GEMMs faster than the host can queue them.

So overlap needs an expert kernel whose cost does not scale with the number of calls: no host sync and few launches, such as vLLM's single Triton grouped GEMM with tuned block sizes (see [Next steps](#next-steps)). With such a kernel, the communication this run already hid (about 330 ms of the 1349 ms ThunderEP step) would be a net gain of roughly 25% of prefill. Until then overlap is off by default (`thunderep_overlap=False`).

### DMA chunk pipelining on and off

Same machine, `bench_ep.py comm`, ThunderEP DMA path, µs per call. With C=4, the download of chunk c runs on one stream while chunk c+1 uploads on the other; C=1 sends each shard as one copy.

| Tokens per rank (shard) | All-gather C=4 | All-gather C=1 | Reduce-scatter C=4 | Reduce-scatter C=1 |
| --- | --- | --- | --- | --- |
| 32 (96 KB) | 785 | 539 | 911 | 470 |
| 512 (1.5 MB) | 670 | 557 | 957 | 690 |
| 2048 (6 MB) | 1511 | 2119 | 2070 | 1935 |
| 8192 (24 MB) | 5694 | 7633 | 7902 | 8782 |

- **Pipelining pays from about 2048 tokens:** all-gather is 29% faster at 2048 tokens and 25% faster at 8192, reduce-scatter 10% faster at 8192.
- **Below that, C=1 wins.** Each chunk adds wait and publish control kernels at a fixed cost (about 80 µs each), which costs more than any pipelining gain on small messages. C should be chosen from the message size, as the fixed-cost model predicts.
- Per-sender flags and per-sender waiting cannot be ablated at N=2 (see [What 2 GPUs cannot test](#what-2-gpus-cannot-test)).

## Analysis and insights

### When DMA pays off: large messages, heavy compute, many GPUs

DMA wins only when three conditions hold together. Large prefill batches on 4 or more fast GPUs meet all three; 2×T4 meets none.

1. **The message is large enough to cover DMA's fixed cost.** Each DMA operation pays a fixed cost to queue the copy and to signal and wait on flags; here that is 0.7–0.9 ms per call. A 96 KB decode message copies in microseconds, so the fixed cost is nearly all of its time. A 6–24 MB prefill message copies in milliseconds, so the same cost becomes a small share.
2. **There is heavy compute to run at the same time.** An SM copy kernel moves bytes with SM threads and needs many warps in flight to fill PCIe; those SMs cannot run expert GEMMs meanwhile. Copy engines are separate hardware, so with DMA the SMs stay free. That matters only in prefill; decode compute is tiny.
3. **Compute is long enough to hide the transfer.** The overlap pipelines work per sender: compute local tokens first, then each sender's tokens as they land. The transfer is hidden only if compute takes about as long as the transfer.

More GPUs and faster GPUs both strengthen the case. Each GPU receives (N−1)·S while its own expert compute stays roughly constant, so communication's share grows with N, and more senders give more pieces to pipeline. A faster GPU shrinks compute and raises communication's share; on 5090s the paper measures 1.20× from the overlap.

### DMA versus SM copies

DMA is slower than SM copies only for small messages; for large ones it matches or beats them and leaves the SMs free.

| Message size | Better path | Why |
| --- | --- | --- |
| Small (decode, up to tens or hundreds of KB) | SM | Lowest latency: one kernel waits on the flag, copies and sets the done flag, with no host involvement. Graph-safe, and decode has no compute to overlap anyway. |
| Large (prefill, MB and up) | DMA | Copy engines stream at full PCIe bandwidth (about 12 GB/s on T4's PCIe Gen3 x16) without using SMs, so expert compute can run at the same time. |
| Large, but nothing to overlap | Roughly a tie | Both are bandwidth-bound; DMA slightly ahead. |

- **DMA's cost is mostly fixed per transfer.** In this implementation it is 0.7–0.9 ms per call, mostly from the one-block Triton wait/publish kernels and cross-stream synchronization. A bare `cudaMemcpyAsync` of a few KB costs about 10 µs, so a leaner DMA path would lose far less on small messages.
- **SM copies need many warps to fill PCIe.** Reads from host memory are especially slow (each load is a PCIe round trip); writes are posted, so SM designs push rather than pull.
- **At 8192 tokens DMA is fastest even timed alone:** all-gather 3.18 ms with DMA, 4.21 ms with SM copies, 4.14 ms with NCCL.

This is why NCCL uses SM kernels throughout (low latency, reduction fused into the copy) and ThunderEP uses DMA only for prefill. On T4 the crossover sits between 2048 and 8192 tokens per rank; cutting DMA's fixed cost with stream memory operations would move it much lower.

### Before the fixes, EP comm time was mostly waiting for the other GPU

In the step profile, most of the time charged to EP communication is one GPU waiting for the other inside a collective, so overlapping transfers cannot remove it.

- **Prefill (8192 tokens per rank, before the fixes):** dispatch costs 4.4 ms per call, matching the microbenchmark (pure transfer). Combine costs about 65 ms per call against a 4.1 ms microbenchmark. Rank 0 holds experts 0–19 and rank 1 holds 20–39; their token counts differ in every layer, so whichever GPU finishes its experts first waits in the combine.
- **Decode (32 sequences per rank):** EP comm reads 21% on one rank but 3% on the other. The 3% figure is the real transfer: 2.35 ms combine + 1.95 ms dispatch ≈ 4.3 ms, which matches 32 layers × about 140 µs. The other rank waited about 28 ms because its peer lost about 21 ms in `moe.align`.
- **The decode stall is a host-side artefact.** In eager decode `moe.align` launches the most small kernels of any region, so a rank whose CPU falls behind leaves its GPU idle there. The ThunderEP run shows the same pattern with ranks swapped. Instrumented steps took about 155 ms, against 130 ms with CUDA graphs, on 4 vCPUs shared by two GPU processes.

After the compute fixes this changed: combine and dispatch now take about their microbenchmark times (8.5 and 5.2 ms per call), so the time is transfer, and overlap can hide it. Load imbalance still matters at larger N.

The fixes for the waiting are not in the transport: prefill needs balanced expert load (placement by measured popularity, or replicated hot experts, as vLLM's EPLB does); decode needs less host work per step, which CUDA graphs already give in serving.

### The single-step gain grows with GPU count and is zero at N=2

A ring all-gather moves 2(N−1)·S per GPU over PCIe and a host-staged single step moves N·S. The traffic ratio 2(N−1)/N is 1.0 at N=2, 1.5 at N=4, 1.67 at N=6 and 1.75 at N=8. The paper measures 1.26× at N=4 and 1.58× at N=6.

### CPU reduce needs calibration, and it never wins at N=2

A host-side sum pays off only when the CPU sums faster than N/(N−2) × the PCIe bandwidth. At N=2 the bound is infinite; at N=4 the CPU must sum at twice PCIe speed. The outcome depends on host memory bandwidth and NUMA layout, so `auto` measures it at start-up. On T4 it chose GPU, matching the paper's decision to reject CPU reduction.

### Fixed cost per operation decides small messages

Each control step costs a fixed o ≈ 80 µs here. Chunking a message of size S into C pieces at bandwidth B gives:

```math
t(C) = \left(1 + \frac{1}{C}\right)\frac{S}{B} + C\,o, \qquad C^{*} = \sqrt{\frac{S}{B\,o}}
```

Pipelining helps only when S/B is much larger than o. At decode sizes (32 tokens = 96 KB) o dominates, which is why decode uses SM copies. Cutting o (stream memory operations instead of kernels) and choosing C from S are the direct fixes.

### Padding versus exchanging sizes first

Every collective needs the receiver to know how many bytes arrive from each sender before it can place them. There are three ways to provide that, and they trade wasted bytes and compute against an extra round trip on the critical path.

| Scheme | How the receiver knows sizes | Cost | Wins when |
| --- | --- | --- | --- |
| Padded all-gather (this implementation, vLLM's all-gather backend) | Every rank pads to the largest rank's token count, so shapes are fixed for the step | Padding rows are sent, reduce-scattered and run through router and experts like real tokens | Ranks carry similar loads, or shapes must be static (decode under CUDA graphs) |
| Variable-size all-gather (sizes per step) | Ranks share their token counts once per step; every layer then sends exact sizes | One small exchange per step, amortized over 2 collectives × 32 layers; dynamic shapes, so eager only | Prefill loads differ a lot between ranks |
| Routing-aware all-to-all (sizes per layer) | Counts depend on the router's choices, so they change every layer and must be exchanged after routing and before the data | One control round trip per layer on the critical path, or padding to the worst case, which gives up the savings | Each token reaches far fewer than N−1 remote ranks, so the saved bytes outweigh the round trip |

**Here the step-level counts cost nothing.** Every rank runs the same scheduler over the whole batch, so each rank already knows every rank's token count (`run_ep` computes `load` per rank and pads to `max(load)`). A variable-size all-gather would need no extra communication, only offsets instead of fixed `T`-row slots.

**What padding wastes depends on imbalance.** In decode the per-rank batches differ by at most a few sequences, so padding costs a few rows. In prefill the scheduler can give one rank an 8192-token chunk and the other a 1000-token chunk. The smaller rank then sends and computes 7192 dummy rows through every MoE layer: wasted PCIe bytes, and wasted expert GEMM time on the peer too. Assigning sequences to balance tokens per rank (not just sequences) shrinks this before any protocol change is needed.

**All-to-all saves almost nothing for this model.** With E experts split evenly over N ranks and top-k routing, a token needs rank d with probability 1 − C(E − E/N, k) / C(E, k). For Granite (E=40, k=8, N=2) that is 0.998, so nearly every token goes to the other rank anyway and the all-gather is already close to the minimum traffic. For a DeepSeek-style model (E=256, k=8, N=8) it is about 0.66, so all-to-all would move roughly two thirds of the all-gather bytes, which can pay for a per-layer size exchange.

**Where the size goes matters on each path.** On the SM path a count can ride in the flag word: the receiving kernel reads it from host memory and copies that many rows, without involving the host CPU. The DMA path needs the count on the host before it can issue `cudaMemcpyAsync`, which means a GPU-to-host sync per layer, around the same 0.1–1 ms fixed cost that already dominates small DMA transfers. The paper found that this cost cancelled the traffic savings and kept padded all-gather / reduce-scatter.

### Host staging memory is small, but containers can block it

The staging buffer is 2·N·N·T·H·bytes, about 200 MB here (N=2, T=8192, H=1536, fp16); it is not the KV cache. Limits that matter in practice:

- Docker's default `/dev/shm` is 64 MB; run with `--shm-size` or `--ipc=host`.
- A container memory limit counts shared memory and pinned pages, so a tight limit gets the process killed.
- Pinned pages cannot be swapped, which reduces RAM left for the OS.

`ulimit -l` did not block `cudaHostRegister`: WSL's 64 MB limit still allowed about 150 MB pinned per process. That limit matters for RDMA memory registration across nodes, not for single-node CUDA pinning.

### Where ThunderEP should pay off

The target is 4 or more PCIe GPUs without peer-to-peer access, such as consumer RTX 4090/5090 boxes, with compute fast enough that communication is a large share of each step.

## What 2 GPUs cannot test

Several of ThunderEP's mechanisms only change anything when there are three or more GPUs, so a 2×T4 run says nothing about their performance. The code for each exists and is covered for correctness by unit tests that run N=4 ranks as processes sharing one or two GPUs. Those tests check flags, credits and results, not speed.

| Mechanism | What happens at N=2 | First N where it matters | What to measure there |
| --- | --- | --- | --- |
| Single-step exchange instead of the ring (paper 4.2) | Ring and single step both move 2S per GPU (ratio 2(N−1)/N = 1), so there is no traffic saving to measure | N=3 (1.33× less traffic), N=4 (1.5×); the paper reports 1.26× at N=4 and 1.58× at N=6 | All-gather and reduce-scatter latency against NCCL across message sizes |
| Waiting per sender instead of for all senders | There is one sender, so "first sender done" and "all senders done" are the same event | N=3; grows with N and with skew between senders | Time from the first chunk landing to the first expert GEMM, with one rank deliberately slowed |
| Credits from several receivers | Each buffer has a single reader, so a credit wait checks one ack | N=3 | Upload stalls on credits when one receiver lags |
| Partial CPU reduction | The CPU must sum faster than N/(N−2) × PCIe bandwidth: an infinite bound, so it can never win | N=4 (CPU must sum at 2× PCIe), N=8 (1.33×) | `auto` calibration result and combine latency, on hosts with different DRAM bandwidth |
| Host memory and PCIe topology | Two writers and two readers do not load host DRAM; both T4s have their own path to the CPU | 4–8 GPUs, especially several behind one PCIe switch or across two CPU sockets | Combine and dispatch latency as GPUs are added; NUMA placement of the staging buffer |
| Overlap pipelined across senders | One remote slice, split into chunks; this run hid about 75% of EP communication, but every chunk is another expert call | N=3 and up: N−1 remote slices give the compute more pieces to pipeline | Exposed communication per prefill step with overlap on and off |
| Routing-aware all-to-all | 99.8% of tokens need the other rank anyway (E=40, k=8), so no bytes would be saved | Many ranks with many experts: about 66% of all-gather bytes at N=8, E=256, k=8 | Bytes moved and per-layer size-exchange cost |
| Expert load imbalance (EPLB) | Only one pair of ranks; imbalance shows up as one rank waiting for the other | Larger N: the slowest rank sets the pace and max/mean load grows with N | Combine wait per layer with EPLB on and off |

**How to test these.** The paper's target is several consumer GPUs without P2P, such as 4–8 RTX 4090 or 5090 cards in one box; rented multi-GPU consumer machines fit. Running 4 ranks on 2 GPUs (2 processes per GPU) checks correctness only, because the two processes on a GPU share its PCIe link and SMs, which distorts every timing.

## Next steps

1. **Make the overlap pay off.** It already hides about 330 ms of transfer per prefill step; what is missing is an expert kernel whose cost does not grow with the number of calls (item 3). Then turn `thunderep_overlap` on by default, and choose the compute granularity (per chunk or per sender) from the chunk size.
2. **Balanced expert placement: not built here; test it in the vLLM demo.** Most of the time charged to EP communication is one GPU waiting for the other, and the cause is expert load imbalance, which placement fixes and transport changes cannot. vLLM has this as EPLB (expert-parallel load balancer, `--enable-eplb`, off unless set). It should be enabled in any real EP deployment, so the vLLM demo should run with it on and check that ThunderEP works with it:
   - **Token path:** dispatch and combine move tokens, not experts, and the host buffers are sized by token count, so remapping experts to ranks or adding redundant copies should not affect the transport. Confirm outputs still match NCCL with EPLB on.
   - **Rebalancing step:** EPLB moves expert weights between GPUs with its own collectives. On PCIe without P2P that traffic goes through NCCL, not ThunderEP; measure how long one rebalance stalls serving.
   - **CUDA graphs:** ThunderEP's decode kernels read the round number from device memory, so captured graphs stay valid as long as EPLB swaps weights in place (same addresses). Check that rebalancing does not force a graph recapture or reset the flag/round state.
   - **Expected gain:** the profile suggests prefill combine waits shrink from tens of ms per layer toward the 4 ms transfer time. Compare EP comm time with EPLB on and off.
3. **Adopt vLLM's fused-MoE conventions.** In decode the Triton grouped GEMM reads expert weights at about 35 GB/s against T4's 320 GB/s peak, and prefill relies on a per-expert cuBLAS loop that needs a host sync per layer (per chunk with overlap). vLLM's design has a single path for both phases:
   - token-to-expert sorting in one kernel (`moe_align_block_size`);
   - a Triton grouped GEMM with block sizes tuned per GPU and expert shape, stored as JSON configs;
   - router weights applied inside the second GEMM;
   - an expert map that marks experts on other ranks.

   That path has no host sync, so it works under CUDA graphs and does not stall the overlap. It is not automatically the fastest choice on T4: vLLM's faster MoE backends (CUTLASS grouped GEMM, FlashInfer, DeepGEMM) need Ampere or newer, and as far as we know vLLM ships no tuned configs for T4, so the kernel would need tuning with its `benchmark_moe.py` script.
4. **Fuse the reduce-scatter sum.** The DMA reduce-scatter sums downloaded partials in a separate pass; summing as each chunk lands would remove most of the 32% gap to NCCL at 8192 tokens.
5. **Choose the path by message size, not by phase.** On T4 the SM path matches NCCL up to 8192 tokens per rank, so small prefill steps should use it.
6. **Cut DMA's fixed cost.** Replace the one-block wait/publish kernels with stream memory operations (`cuStreamWaitValue32` / `cuStreamWriteValue32`) to bring the 0.7–0.9 ms per call toward the ~10 µs of a bare copy.
7. **Test on 4 or more GPUs,** where single-step exchange has an algorithmic advantage over the ring (1.5× less traffic at N=4).
8. **Port to vLLM** as an all-gather / reduce-scatter backend option, alongside the existing NCCL path.

## Reproducing

From the repository root (Kaggle 2×T4: `scripts/kaggle_ep.sh` and `scripts/kaggle_profile.sh` run everything below and print the tables; `QUICK=1` skips the collective microbenchmarks):

| What | Command |
| --- | --- |
| Unit tests | `python -m pytest tests/test_fused_moe.py tests/test_thunderep.py` |
| Hugging Face reference | `python bench_ep.py hf-ref --dtype float16 --out ref.json --output-len 64` |
| Accuracy | `python bench_ep.py check --dtype float16 --ref ref.json --output-len 64 --ep 2 --ep-comm thunderep` |
| Collectives alone | `python bench_ep.py comm --dtype float16 --ep 2 --ep-comm thunderep` |
| End to end | `python bench_ep.py bench --dtype float16 --ep 2 --ep-comm thunderep --num-seqs 24 --input-len 1024 --output-len 32` |
| Step profile | `python bench_ep.py profile --dtype float16 --ep 2 --ep-comm thunderep --num-seqs 64 --input-len 1024 --output-len 16` |
| Prefill overlap (off by default) | add `--thunderep-overlap` to `bench` or `profile` |
| DMA chunk ablation | `python bench_ep.py comm --dtype float16 --ep 2 --ep-comm thunderep --thunderep-chunks 1` |
