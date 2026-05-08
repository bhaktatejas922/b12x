# Qwen3.5 PCIe AllReduce Research Plan

Date: 2026-05-05
Updated: 2026-05-07

## Goal

Improve Qwen3.5-397B-A17B-NVFP4 prefill speed on 4x RTX PRO 6000 Blackwell by building on the current b12x PCIe oneshot allreduce path.

Primary target: reduce allreduce time in the SGLang Qwen35 profile enough to materially improve average prefill tok/s over 32k, 64k, and 128k prompts.

Current user-level performance goal for the broader Qwen35 effort: reach a
measured combined speedup of at least 50% across prefill and decode, with spec
decoding enabled for decode claims. This allreduce track must contribute a real
prefill win and must not break the current spec-decoding decode path.

Current known profile:

- Best measured serving config: `chunked_prefill_size=65536`.
- Prefill average over 32k/64k/128k: 15388 tok/s.
- Top nsys kernel group: NCCL BF16 allreduce at ~34% GPU kernel time.
- b12x PCIe oneshot kernel is active but only ~3% GPU kernel time, so coverage/routing and large-message behavior are the first hypotheses.

Updated local-mounted baseline for promotion decisions:

- Baseline artifact:
  `benchmarks/qwen35/runs/local_mount_baseline_64k_fixed_20260505_072834/benchmark.json`.
- Prefill average over 32k/64k/128k: 15,631 tok/s.
- Decode c4/32k: 401.9 tok/s.
- Current best spec-decoding artifact:
  `benchmarks/qwen35/runs/local_spec3_draft4_maxtok450k_prune_64k_20260505_115543/benchmark.json`.
- Current best prefill average: 15,959 tok/s; decode c4/32k: 490.1 tok/s.

## Required Source Context

Read and applied before continuing on 2026-05-07:

- `.agents/skills/autoresearch/SKILL.md`
- `.agents/skills/kernels/SKILL.md`
- `.agents/skills/b12x/SKILL.md`
- `.agents/skills/cudnn-frontend/SKILL.md`
- Full parent `sm120/sm120-cutedsl-kernels/` reference set.
- `research/cudnn-frontend` refreshed on `main` at
  `834c38840be309cd2f8c6e41c6db77ad50026231`.

cuDNN Frontend is a SOTA reference only. Any borrowed idea must be translated
to SM120: `mma.sync.aligned` or simple CUDA reductions instead of SM100
`tcgen05`, no TMEM assumptions, 1x1x1 clusters, <=99 KB smem/CTA, 48 resident
warps/SM, current-stream launch, prewarm before graph capture, and 1:1 kernel
comparison before full serving tests.

## Research Discipline

Use the autoresearch loop:

1. Record a baseline before a code change.
2. Make one coherent change.
3. Commit the change before benchmark runs.
4. Run focused correctness tests first.
5. Run the b12x PCIe allreduce microbenchmark.
6. Promote only promising candidates to Qwen35 serving benchmarks.
7. Keep a change only when it beats the keep rule below; otherwise revert only that experiment commit.
8. Log every keep/discard decision here and in `results.tsv`.

Keep rule:

- Microbench: hot-size allreduce latency improves by at least 10% with no more than 5% small-message regression.
- Serving: average 32k/64k/128k prefill improves by at least 8%, c4/32k decode regresses less than 3%, and correctness passes.

## Kernel Hypothesis Requirements

Every all-reduce or CuTe DSL plan must explain why the kernel should be faster
before code or full serving tests:

- Target shape and profile share: exact dtype/shape/bytes and where it appears
  in the Qwen3.5 nsys profile.
- Work mapping: CTA count, threads, warps per CTA, expected occupancy against
  SM120's 48 resident warps/SM, register pressure, and shared-memory use
  against the 99 KB/CTA limit.
- Atoms and memory operations: vector width, load/store coalescing, reduction
  atom or warp-level primitive, any CuTe DSL copy/MMA/reduction atom, and why
  it reduces instructions or memory transactions.
- Synchronization: cross-GPU barriers, atomics, memory fences, CUDA graph
  capture constraints, and the exact aliasing/reuse contract for registered
  buffers.
- Traffic model: local DRAM bytes, PCIe peer-read bytes, output write bytes,
  and whether the change removes a copy, reduces remote reads, or improves L2
  reuse.
- Falsifiable prediction: expected isolated speedup and the benchmark that must
  pass before the change can be promoted.

Full Qwen serving tests are intentionally scarce. They require a long 4-GPU
checkpoint load before the benchmark, so use them only after focused correctness
and isolated microbenchmarks show a high-confidence win. Failed or interrupted
serving runs still get logged, but they should not become the normal search
loop.

## SM120/cuDNN-Informed Next Gate

The standalone allreduce kernel is now a measured but insufficient isolated
win. The next high-confidence allreduce-family target is fused allreduce +
residual + RMSNorm, inspired by cuDNN Frontend's Llama analysis where replacing
normalization paths cut hundreds of launches and made forward materially faster.

Target shape:

- BF16 contiguous hidden states `[tokens, 4096]` on TP=4.
- Hot sizes: 1024, 8192, and 65536 Qwen tokens, corresponding to 8 MiB, 64 MiB,
  and 512 MiB BF16 payloads per allreduce tensor.
- Serving profile share: NCCL BF16 allreduce about 35%; fused add RMSNorm about
  2.2%; together about 37%.

Why it should be faster:

- Standalone in-place RSAG removes large IPC eager buffers and is 10-16% faster
  than NCCL in isolation, but still leaves a following residual/RMSNorm read and
  write of the full hidden tensor.
- A fused path can reduce owner shards, add residual, write residual output,
  compute row sumsq, and normalize with fewer launches and less DRAM traffic
  than NCCL + separate fused add RMSNorm.
- Hidden size 4096 maps cleanly to 128-256 thread row reductions. Use warp
  reductions plus only cross-warp shared partials; no global atomics should be
  needed for row-local sumsq.
- The kernel is bandwidth and synchronization limited. Shared memory should
  stay far below 99 KB/CTA; register pressure should preserve useful occupancy
  under SM120's 48 resident warps/SM.

Verification before full Qwen:

1. Inspect SGLang/B12X call sites and freeze the exact tensor ABI.
2. Build a 1:1 paired harness with the same tensors:
   NCCL allreduce + existing fused add RMSNorm, RSAG + existing fused add
   RMSNorm, and the fused candidate.
3. Correctness gates: max abs/mean abs/relative error plus row norm invariants
   against PyTorch/NCCL reference.
4. Timing gate: warmed CUDA-event median must improve at least 15% over the
   best non-fused path before any full server benchmark.
5. Only after that run one full Qwen validation with spec decoding and all route
   stats enabled.

## Implementation Queue

1. Instrument the existing b12x runtime.
   - Env-gated stats path: `B12X_PCIE_AR_STATS_DIR`.
   - Count eligibility checks by dtype, shape, bytes, device, and rejection reason.
   - Count allreduce calls by mode: eager/double-buffer, explicit registered, graph/registered.

2. Build the standalone benchmark.
   - Command:
     ```bash
     torchrun --standalone --nproc_per_node=4 benchmarks/benchmark_pcie_allreduce.py
     ```
   - Compare NCCL eager, NCCL graph, b12x eager, b12x graph, and b12x explicit registered.
   - Sweep Qwen hidden-state tensors `[tokens, 4096]` and raw byte sizes.

3. Tune the current oneshot kernel.
   - Knobs:
     - `B12X_PCIE_ONESHOT_THREADS`
     - `B12X_PCIE_ONESHOT_BLOCK_LIMIT`
     - `B12X_PCIE_ONESHOT_AUTOTUNE_CEILING`
   - Do not increase `kMaxBlocks` until benchmark data shows the 36-block cap is limiting large messages.

4. Remove unnecessary eager copies.
   - Use explicit IPC registration for stable input tensors.
   - Bypass eager double-buffer copy when `peer_input_ptrs` are supplied.
   - Validate registration in non-default streams and CUDA graphs.

5. Design the large-message kernel only after the above data.
   - First candidate: TP=4 BF16 zero-copy RSAG-style allreduce.
   - Keep the existing oneshot path for small messages.
   - Route by measured size table.
   - Implement as an opt-in registered-input/output path first; only promote
     to default routing after correctness and benchmark data beat NCCL on the
     Qwen prefill payload sizes.
   - For production-style eager prefill, prefer a buffered RSAG variant that
     reuses the existing runtime-owned IPC double buffers and copies the final
     result back to a normal output tensor. This preserves caller ownership
     semantics and avoids registering transient PyTorch allocations.

6. Design fused allreduce + residual + RMSNorm.
   - First target shape: contiguous BF16 `[tokens, 4096]`, TP=4.
   - Semantics: `residual_out = allreduce(input) + residual`; `norm_out = rmsnorm(residual_out, weight, eps)`.
   - Do not edit SGLang integration outside `./b12x` without explicit approval.

## Progress Log

- 2026-05-05: Created research plan and initial result ledger.
- 2026-05-05: Added env-gated b12x runtime stats, current-kernel tuning knobs, explicit registered input support, and the distributed PCIe allreduce benchmark.
- 2026-05-05: Verified focused unit tests in `qwen35-sglang-local:latest` with mounted source: `13 passed`. CUDA extension compilation reached import, but import could not complete without host driver libraries in the no-GPU container (`libcuda.so.1` missing).
- 2026-05-05: First 4-GPU smoke run exposed that pure NCCL process groups cannot exchange Python objects on `device="cpu"`. Updated object exchange to use the current CUDA device for NCCL groups.
- 2026-05-05: Explicit tensor registration exposed a CUDA IPC handle-size mismatch: CUDA C++ returned a 64-byte handle while the Python ctypes wrapper expected 128 bytes. Updated the wrapper to accept shorter driver handles by zero-padding to the local ctypes struct size.
- 2026-05-05: Completed 4-GPU microbenchmark sweep. b12x oneshot is better for tiny messages (16 KiB: 0.0082 ms vs NCCL 0.0158 ms) and roughly tied near 1 MiB, but loses on Qwen prefill payloads (8 MiB: 0.647 ms vs NCCL 0.510 ms; 512 MiB: 41.035 ms vs NCCL 30.405 ms). Conclusion: keep oneshot for small messages; do not widen large-message routing without a new algorithm.
- 2026-05-05: Tested `B12X_PCIE_ONESHOT_BLOCK_LIMIT=188` after temporarily raising internal block capacity. It did not improve bandwidth (8 MiB b12x graph 0.652 ms; 512 MiB 40.995 ms), so the capacity change was reverted.
- 2026-05-05: Implemented an opt-in registered reduce-scatter/all-gather PCIe allreduce kernel (`all_reduce_rsag`) plus benchmark mode `b12x-rsag-registered`. Focused unit tests pass in the Docker image: `18 passed`.
- 2026-05-05: Added a completion barrier to RSAG so peer output buffers are not reused before all ranks finish all-gather. This keeps repeated collectives safe even when data changes between calls.
- 2026-05-05: Added buffered RSAG (`all_reduce_rsag_buffered`) using the existing eager IPC double buffers, an env-gated automatic route (`B12X_PCIE_RSAG_MIN_SIZE`), and benchmark mode `b12x-rsag-buffered`. Focused unit tests pass in the Docker image: `21 passed`.
- 2026-05-05: Direct registered RSAG microbench: all correct; 8 MiB 0.411 ms vs NCCL 0.510 ms; 512 MiB 26.424 ms vs NCCL 30.381 ms. Tiny 16 KiB stays with one-shot: 0.0083 ms vs direct RSAG 0.0151 ms.
- 2026-05-05: Buffered RSAG microbench: all correct; 8 MiB 0.421 ms vs NCCL 0.509 ms; 512 MiB 28.091 ms vs NCCL 30.431 ms. `B12X_PCIE_RSAG_MIN_SIZE=1MB` smoke verified the existing `all_reduce` API routes large eager calls to buffered RSAG and keeps 16 KiB on one-shot.
- 2026-05-05: Captured Nsight traces for both direct and buffered 64 MiB RSAG. Buffered 64 MiB trace reports RSAG kernel avg ~3.293 ms and device-to-device copy overhead avg ~56 us across copies.
- 2026-05-05: Ran a short Qwen serving benchmark with local b12x mounted, `chunked_prefill_size=65536`, `--pcie-oneshot-allreduce-max-size 512M`, and `B12X_PCIE_RSAG_MIN_SIZE=1MB`. Prefill average over 32k/64k/128k was 13,559 tok/s, below the 15,388 tok/s baseline; c4/32k decode was 428.8 tok/s. Decision: keep the kernel, discard this serving configuration pending nsys diagnosis.
- 2026-05-05: Removed buffered RSAG's final D2D copy by gathering directly into the caller output. Focused distributed tests pass (`21 passed`), and microbench remains faster than NCCL on large Qwen-sized payloads: 8 MiB 0.417 ms vs 0.511 ms; 512 MiB 27.354 ms vs 30.505 ms.
- 2026-05-05: Added a route-gap guard so `B12X_PCIE_RSAG_MIN_SIZE` does not make medium tensors route through one-shot when they are too small for RSAG but larger than the old one-shot cap.
- 2026-05-05: Serving validation for route-gap RSAG was negative. A 512M cap caused decode OOM; 384M avoided OOM but prefill averaged only 14,070 tok/s versus the 15,631 local-mounted baseline. Decision: keep the microkernel work and guard, but do not enable RSAG in Qwen serving without a memory-neutral integration.
- 2026-05-06: Resumed memory-neutral in-place RSAG validation. Focused tests
  pass in Docker with mounted B12X source: `26 passed`.
- 2026-05-06: In-place registered RSAG paired benchmark is correct and matches
  direct registered RSAG while avoiding the serving large-buffer issue:
  8 MiB NCCL 0.5092 ms vs in-place 0.4273 ms; 64 MiB NCCL 3.9429 ms vs
  in-place 3.3997 ms; 512 MiB NCCL 30.3551 ms vs in-place 27.2428 ms.
- 2026-05-06: Route smoke with `B12X_PCIE_INPLACE_RSAG=1`,
  `B12X_PCIE_INPLACE_RSAG_REGISTERED=1`, and `B12X_PCIE_RSAG_MIN_SIZE=1MB`
  confirmed `rt.should_allreduce_inplace(inp)` and repeated `all_reduce_inplace`
  correctness for 8 MiB and 64 MiB tensors. Stats files record
  `mode=rsag_registered_inplace` for both sizes on all ranks.
- 2026-05-07: Refreshed cuDNN Frontend and translated its grouped GEMM, SDPA,
  and Llama norm-fusion lessons through SM120 constraints. Plan change: do not
  spend the next expensive run on broad flags; proceed with either a sparse
  in-place RSAG serving validation or, preferably, the fused
  allreduce/residual/RMSNorm 1:1 harness.
- 2026-05-07: Added `benchmarks/benchmark_ar_rmsnorm.py`, a paired 4-GPU
  harness for the exact NCCL allreduce + `sgl_kernel.fused_add_rmsnorm` path
  versus b12x in-place registered RSAG + the same norm kernel.
- 2026-05-07: Paired AR+RMSNorm benchmark result: in-place RSAG + SGLang norm
  is faster than NCCL + SGLang norm by 17.6% at 8 MiB, 13.8% at 64 MiB, and
  11.8% at 512 MiB. Numerical deltas versus NCCL are BF16 reduction-order
  sized (`max_abs=0.125`, `mean_abs≈0.0018`), so this path requires serving/KLD
  validation before promotion.
- 2026-05-07: Implemented a single-kernel RSAG + residual + RMSNorm prototype
  using row-stable block ownership, 256-thread CTAs, warp reductions, and no
  global atomics. Initial bug: phase-1 row ownership used a different block id
  from phase-2 gather, violating the per-block barrier contract. After fixing
  row `r` to stay on block `r % gridDim.x`, deterministic smoke passed, but
  the kernel was slower than in-place RSAG + existing SGLang norm (188 blocks:
  8 MiB 0.597 ms, 64 MiB 5.031 ms, 512 MiB 41.599 ms). Decision: discard the
  fused prototype and keep only the paired harness.

## Plan Changes

- 2026-05-05: Start with measurement and no-copy explicit registration before a new RSAG kernel. Reason: nsys showed most allreduce time still in NCCL, while current b12x path is already active but has limited coverage.
- 2026-05-05: Promote zero-copy RSAG/ring design over oneshot block tuning for large prefill. Reason: the sweep shows current oneshot is bandwidth-limited around 13 GB/s effective payload while NCCL reaches ~17 GB/s on the same payloads.
- 2026-05-05: Keep RSAG out of default SGLang routing until benchmarked. Reason: it requires both input and output buffers to be IPC-registered and has a stronger synchronization contract than the existing one-shot eager path.
- 2026-05-05: Add buffered RSAG before any SGLang integration. Reason: direct registered output buffers are good for proving the kernel, but serving needs stable semantics for transient output tensors.
- 2026-05-05: Do not promote `pcie_oneshot_allreduce_max_size=512M` broadly from the first serving run. Reason: the microbench win did not translate to end-to-end prefill in the short Qwen benchmark, likely because routing/capture mix or secondary effects changed more than the isolated allreduce kernel.
- 2026-05-05: Move the next all-reduce work from "bigger standalone buffers" to "memory-neutral fusion or graph-stable direct registration." Reason: the serving regressions are now dominated by workspace headroom and routing side effects, not isolated RSAG kernel latency.
- 2026-05-05: Broaden the performance search to MoE/GDN/logits after the all-reduce route-gap tests. Reason: flag-only all-reduce tuning has not produced the required 50% combined speedup, and the nsys profile shows b12x MoE plus BF16 projection/GDN work as the next largest controllable shares.
- 2026-05-06: Add explicit kernel-hypothesis and test-budget gates to every future plan. Reason: full Qwen serving runs are long and expensive, so they should follow strong isolated evidence and a clear SM120 warp/atom/memory/synchronization argument, not exploratory flag sweeps.
- 2026-05-07: Promote fused allreduce + residual + RMSNorm to the next
  allreduce-family design gate. Reason: in-place RSAG alone is a valid
  memory-neutral isolated win, but Amdahl says a 10-16% win inside the NCCL
  bucket is not enough for the user target. Fusing the immediate norm/residual
  consumer is the plausible way to reduce both communication-adjacent memory
  traffic and launch count.
- 2026-05-07: Discard the first single-kernel fused AR/RMSNorm design. Reason:
  on SM120/PCIe the required extra cross-rank barrier plus under-optimized row
  norm work outweighed the saved launch and intermediate traffic. The better
  short-term allreduce path is memory-neutral in-place RSAG with KLD/serving
  validation; the next large speedup must come from another hot bucket such as
  MoE main kernel/planning or FlashInfer prefill.
