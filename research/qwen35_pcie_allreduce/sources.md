# PCIe AllReduce Research Sources

## Local Code

- `b12x/b12x/distributed/pcie_oneshot.cu`
  - Current kernel is a one-stage peer-read allreduce.
  - It uses 16-byte packed loads/stores, a start-only system-scope barrier, and double-buffered eager IPC workspaces.
  - Default launch is 512 threads and at most 36 CTAs.

- `b12x/b12x/distributed/pcie_oneshot.py`
  - Owns IPC setup, eager buffers, CUDA graph registration, and crossover benchmarking.
  - Prior auto crossover ceiling was 1 MiB.

## External Ideas

- MSCCL++
  - Relevant idea: registered-buffer zero-copy reduce-scatter/allgather for inference collectives.
  - Use as algorithmic reference, not as a dependency for b12x.

- TensorRT-LLM and FlashInfer
  - Relevant idea: fused allreduce + residual + RMSNorm is a real inference optimization.
  - For SM120, implement in b12x rather than relying on FlashInfer's current SM90/SM100-gated path.

- NCCL
  - Must remain the baseline for large messages.
  - Compare NCCL eager and CUDA graph replay separately.

- PyTorch symmetric memory
  - Relevant model: explicit peer buffers, signal pads, and graph-compatible communication kernels.
  - Use the structure as inspiration while keeping b12x's CUDA IPC runtime.

## Current Hypotheses

1. Large reductions fall back to NCCL because current b12x routing and auto crossover are too conservative.
2. The eager D2D copy into b12x IPC buffers is material for large prefill tensors.
3. A single-stage peer-read kernel is likely latency-friendly but weak for large messages.
4. Fusing residual/RMSNorm may beat standalone allreduce tuning by removing extra memory traffic.
