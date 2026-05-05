# Qwen3.5 PCIe AllReduce Research Plan

Date: 2026-05-05

## Goal

Improve Qwen3.5-397B-A17B-NVFP4 prefill speed on 4x RTX PRO 6000 Blackwell by building on the current b12x PCIe oneshot allreduce path.

Primary target: reduce allreduce time in the SGLang Qwen35 profile enough to materially improve average prefill tok/s over 32k, 64k, and 128k prompts.

Current known profile:

- Best measured serving config: `chunked_prefill_size=65536`.
- Prefill average over 32k/64k/128k: 15388 tok/s.
- Top nsys kernel group: NCCL BF16 allreduce at ~34% GPU kernel time.
- b12x PCIe oneshot kernel is active but only ~3% GPU kernel time, so coverage/routing and large-message behavior are the first hypotheses.

## Research Discipline

Use the autoresearch loop:

1. Record a baseline before a code change.
2. Make one coherent change.
3. Commit the change before benchmark runs.
4. Run focused correctness tests first.
5. Run the b12x PCIe allreduce microbenchmark.
6. Promote only promising candidates to Qwen35 serving benchmarks.
7. Keep a change only when it beats the keep rule below; otherwise revert only that experiment commit.

Keep rule:

- Microbench: hot-size allreduce latency improves by at least 10% with no more than 5% small-message regression.
- Serving: average 32k/64k/128k prefill improves by at least 8%, c4/32k decode regresses less than 3%, and correctness passes.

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

## Plan Changes

- 2026-05-05: Start with measurement and no-copy explicit registration before a new RSAG kernel. Reason: nsys showed most allreduce time still in NCCL, while current b12x path is already active but has limited coverage.
- 2026-05-05: Promote zero-copy RSAG/ring design over oneshot block tuning for large prefill. Reason: the sweep shows current oneshot is bandwidth-limited around 13 GB/s effective payload while NCCL reaches ~17 GB/s on the same payloads.
- 2026-05-05: Keep RSAG out of default SGLang routing until benchmarked. Reason: it requires both input and output buffers to be IPC-registered and has a stronger synchronization contract than the existing one-shot eager path.
- 2026-05-05: Add buffered RSAG before any SGLang integration. Reason: direct registered output buffers are good for proving the kernel, but serving needs stable semantics for transient output tensors.
