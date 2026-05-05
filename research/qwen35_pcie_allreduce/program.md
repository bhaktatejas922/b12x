# Program: Qwen35 PCIe AllReduce

Work only inside `./b12x` unless explicitly approved.

Follow this loop:

1. Check `git status --short --branch`.
2. Read `research/qwen35_pcie_allreduce/plan.md` and `results.tsv`.
3. Run or record the relevant baseline.
4. Change one thing.
5. Run the narrowest correctness test.
6. Benchmark the exact shapes affected by the change.
7. Append one row to `results.tsv`.
8. Commit only improvements; revert losing experiment commits.

Primary benchmark:

```bash
torchrun --standalone --nproc_per_node=4 benchmarks/benchmark_pcie_allreduce.py \
  --output research/qwen35_pcie_allreduce/artifacts/pcie_microbench.json
```

Useful serving telemetry:

```bash
export B12X_PCIE_AR_STATS_DIR=/workspace/b12x-pcie-ar-stats
```

Keep result notes terse. Record exact commands, env vars, commit, artifact paths, and whether the result was kept or discarded.
