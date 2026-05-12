# DSv4 M16/M32 Forced Dynamic Graph Failure

Date: 2026-05-11

Command shape:

```bash
python3 b12x/benchmarks/benchmark_dsv4_moe.py \
  --batch-sizes 16 32 \
  --no-flush-l2 \
  --candidate-disable-dsv4-direct \
  --candidate-static-cutover-pairs 0 \
  --candidate-scalar-a1-gscale
```

Result:

- Eager-only forced dynamic launches completed for M16 and M32 with
  `--profile-direct-eager-only`.
- CUDA graph replay segfaulted before producing timing.
- Repeating graph replay without `--candidate-scalar-a1-gscale` also segfaulted
  for M16.

Decision:

Discard forced generic dynamic as a DSv4 C16 promotion path. The serving path
requires CUDA graph replay, so eager-only dispatch is not sufficient evidence.
