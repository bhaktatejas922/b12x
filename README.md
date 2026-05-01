# b12x DSv4 Flash SM120 Notes

`b12x` is an SM120/SM121 CuTe DSL kernel library for NVFP4 LLM
inference. This branch also carries the DSv4 Flash TP4 serving work used to
run DeepSeek V4 Flash on one pod with four RTX PRO 6000 Blackwell GPUs.

The current goal is host-side **output tokens/sec** at concurrency 8. We are
not assuming NVLink, TP2/DP2, or MTP retraining.

## Current Validated Result

The latest baked image reproduces the local fast stack without mounting local
source code:

```text
Image:
europe-west4-docker.pkg.dev/telemetron-production/sglang/dsv4-flash-sm120:c8-700-b12x-3915ad6-v1dd2b5e1

Digest:
sha256:f173e20cd4eef8b923df85c1b99a6e30b60b334fac9f2c485a618b1bf106998c
```

The same digest was also pushed as `codex-latest` at the time of validation.

Validated output-token throughput:

| Run | Concurrency | Requests | Output tokens | Elapsed s | Output tok/s |
|---|---:|---:|---:|---:|---:|
| `rc260-baseline-canary-c1.json` | 1 | 8 | 8192 | 44.348 | 184.72 |
| `rc260-baseline-canary-c2.json` | 2 | 16 | 16384 | 52.562 | 311.71 |
| `rc260-baseline-canary-c4.json` | 4 | 32 | 32768 | 67.296 | 486.92 |
| `rc259-baseline-canary-c8-repeat.json` | 8 | 64 | 65536 | 83.516 | 784.72 |
| `rc264-baked-v1fixed-c8.json` | 8 | 64 | 65536 | 84.506 | 775.52 |

The promoted baked-image number is `775.52` output tok/s at C8. The `784.72`
run came from the controlled local stack before baking; the fixed baked image
is close enough to treat the stack as reproduced.

## What Changed

The validated B12x commit is:

```text
3915ad66999cffbd758bfe927531d9d9154008f7
Add DSv4 SM120 decode fast paths
```

The committed files are intentionally small and focused:

- `b12x/distributed/pcie_oneshot.py`
- `b12x/integration/dsv4_allreduce_patch.py`
- `b12x/integration/_silu_dsv4_decode.py`
- `b12x/integration/tp_moe.py`
- `b12x/moe/fused/static.py`
- `tests/test_dsv4_allreduce_patch.py`
- `tests/test_track_f2_dsv4_silu_direct.py`
- `tests/track_f2_dsv4_silu_direct_validate.py`

The branch is pushed to the private org repo:

```text
https://github.com/morphllm/b12x
branch: dsv4-sm120-c8-700-moe-m2
```

### PCIe One-Shot AllReduce

The first real win was replacing small BF16 TP4 AllReduce calls with a
cuda-graph-safe PCIe one-shot path.

Important behavior:

- enabled with `B12X_USE_PCIE_AR=1`;
- serving max token bucket is `B12X_PCIE_AR_MAX_TOKENS=32`;
- shapes are prewarmed before CUDA graph capture;
- larger `T=64/96` looked faster in the standalone microbench but regressed
  inside the full DSv4 graph-captured schedule, so serving keeps `T<=32`.

This path is still active in the best C8 stack.

### DSv4 FP4 MoE Path

The second win was making the b12x FP4 MoE path useful for DSv4's live TP4
decode shapes.

Important serving knobs:

```bash
B12X_FP4_MOE=1
B12X_MICRO_COMPACT_CUTOVER_PAIRS=100
B12X_MICRO_MAX_ACTIVE_CLUSTERS=188
B12X_STATIC_COMPACT_CUTOVER_PAIRS=200
B12X_MICRO_CUTOVER_TOKENS=8
B12X_DYNAMIC_ENABLE_MULTICTA=1
```

The server log should include:

```text
[B12X_FP4_MOE] b12x_moe_fp4 succeeded for prefix-style call
```

This is not just a launch flag by itself; the branch also carries DSv4-specific
gating, static-kernel tuning, and integration cleanup so the MoE path fires in
the production decode stack.

### Baked SM120 Sparse Decode Extension

The first baked image was slower because it contained the older SM120 V1 sparse
decode extension. The controlled fast run used a newer extension.

The fixed image bakes both validated artifacts:

- B12x commit `3915ad66999cffbd758bfe927531d9d9154008f7`;
- SM120 V1 sparse decode extension hash
  `dd2b5e1fc308418ddbac4032d020bfdafebc62c535c6bd412b467b143661ee6d`.

Without the correct V1 extension, C8 dropped to about `644-656` output tok/s.
With it baked, C8 recovered to `775.52`.

## Required Serving Shape

The speed result assumes the TP4 DSv4 serving shape, not arbitrary defaults.

Important SGLang args:

```bash
--tensor-parallel-size 4
--cuda-graph-max-bs 32
--max-running-requests 16
--moe-runner-backend flashinfer_cutlass
--fp4-gemm-backend flashinfer_cutlass
--speculative-algorithm EAGLE
--speculative-num-steps 3
--speculative-num-draft-tokens 4
--speculative-attention-mode decode
```

Important DSv4 env:

```bash
SGLANG_DSV4_FP4_EXPERTS=1
SGLANG_DSV4_MODE=2604
SGLANG_DSV4_2604_SUBMODE=2604A
SGLANG_FIX_DSV4_BASE_MODEL_LOAD=1
SGLANG_SKIP_CHECKPOINT_LOAD_CHECK=1
```

Do not use broad `PYTHONPATH` overlays for performance validation. They changed
module ordering during testing and caused the SM120 sparse decode patch to fall
back to unsupported stock `flash_mla_cuda.sparse_decode_fwd`.

## Benchmark Contract

The target metric is output tokens/sec from the OpenAI-compatible API. A valid
C8 run is:

- concurrency `8`;
- requests `64`;
- max output tokens `1024`;
- total output tokens `65536`;
- no local source overlay unless the image under test intentionally bakes the
  same code.

Example:

```bash
python3 dsv4-bench/scripts/bench_openai_output_concurrency.py \
  --base-url http://127.0.0.1:8000 \
  --model deepseek-v4-flash \
  --concurrency 8 \
  --requests-per-concurrency 8 \
  --max-tokens 1024 \
  --prompt-chars 1 \
  --output dsv4-bench/notes/<run-name>-c8.json
```

## Rejected Paths

These were tried and should not be retried unless the underlying code path
changes:

- EAGLE parameter search as the primary speed path.
- `SGLANG_OPT_USE_TOPK_V2=1`.
- `SGLANG_OPT_FUSE_WQA_WKV=1`.
- `SGLANG_OPT_FP8_WO_A_GEMM=1`.
- `--num-continuous-decode-steps 2`.
- `MAX_RUNNING_REQUESTS=8` / `CUDA_GRAPH_MAX_BS=16`.
- `CUDA_GRAPH_MAX_BS=64`.
- `B12X_USE_PCIE_AR=0`.
- widening serving PCIe AR to `T=64/96`.
- single-batch overlap and two-batch overlap.
- static MoE tile variants `64x64`, `64x128`, `128x64`, `128x256`.
- static MoE SiLU exp2 approximation.
- the current paired-SiLU MoE prototype, which is not correct.
- the current sparse MLA replacement, which was either unstable or slower.
- the FP4 prologue kernel, because the live checkpoint keeps `wq_a`/`wkv` in
  BF16 and excludes those weights from FP4.

## Current Bottlenecks

The best current profile says the next work must be kernel work, not flag
search.

Profile snapshot, TP0, C8 decode stack:

| Rank | Kernel group | Share |
|---:|---|---:|
| 1 | b12x MoE SiLU | 35.7% |
| 2 | Cutlass BF16 small GEMMs | 15.1% |
| 3 | DSv4 sparse decode | 9.3% |
| 4 | PCIe one-shot AR | 9.1% |
| 5 | Other BF16/FP32 GEMMs and small ops | remainder |

Older profiles showed BF16 small linears as the largest aggregate slice. After
the current MoE and shared-fusion stack, the largest single family is the b12x
MoE SiLU path.

## Path To 1,000 Output Tok/s At C8

Current baked C8 is `775.52`. Reaching `1,000` requires about a `1.29x`
throughput lift, or roughly a `22-23%` reduction in total elapsed decode time.
That is too large for launch args. The only credible path is multiple kernel
wins that compose.

### 1. DSv4-Specific MoE Microkernel / Scheduler

Target slice: b12x MoE SiLU, about `35.7%` of profiled TP0 kernel time.

Goal: reduce this slice by `30-40%`.

Expected E2E lift: `12-17%`.

Hard work required:

- keep expert-level W13/W2 weight reuse; the pair-direct prototype failed
  because it loaded weights once per routed pair;
- specialize for live TP4 C8 buckets, especially `m=32`, `topk=6`, local
  experts, and DSv4's SiLU gate/up/down sequence;
- avoid more tile-only sweeps unless a resource model predicts a win;
- build debug ABIs that separately validate FC1 gate/up, post-SiLU requant,
  FC2, and scatter;
- promote only after the focused MoE harness beats current by at least `1.12x`
  and the full C8 server beats the baked baseline.

This is the highest-leverage path to 1,000.

### 2. Correct SM120 Sparse MLA Kernel For The Live KV Layout

Target slice: DSv4 sparse decode, about `9-14%` depending on profile.

Goal: reduce this slice by `35-50%`.

Expected E2E lift: `4-8%`.

Hard work required:

- target the actual page-major DSv4 KV layout used by the serving checkpoint;
- survive CUDA graph capture and replay;
- keep output numerics within the existing V1 sparse decode tolerance;
- test under the full model, not only a synthetic harness;
- do not promote the previous replacement attempt, which was unstable or
  slower.

This is the second most credible kernel path because the current sparse decode
is an external extension rather than a native b12x CuTe DSL kernel.

### 3. Fuse Communication Into Producer/Consumer Epilogues

Target slice: remaining communication and AR overhead.

Goal: reduce communication-visible time by `20-30%`.

Expected E2E lift: `2-5%`.

Hard work required:

- do not replace all large-T NCCL with standalone PCIe one-shot; that already
  regressed in serving;
- instead fuse reductions into adjacent linear/MoE epilogues or stage them so
  useful work overlaps the PCIe traffic;
- keep CUDA graph safety by prewarming every capture shape;
- prove the change in full C8, because standalone AR microbench wins did not
  translate for `T=64/96`.

### 4. BF16 Small-GEMM Fusion Only Where It Beats The Floor

Target slice: `wq_a`, `wkv`, `wo_a`, `wo_b`, and indexer BF16 GEMMs.

Goal: reduce the aggregate BF16 small-GEMM slice by `10-20%`.

Expected E2E lift: `2-5%`.

Hard work required:

- build for BF16, not FP4; the checkpoint excludes attention small linears from
  FP4;
- avoid pre-combining `wo_a`/`wo_b` if it evicts L2 and loses reuse;
- prove a focused kernel win before integrating;
- treat this as secondary unless profiling shows the slice has grown again.

### 5. Runtime Cleanup After Kernel Wins

Target: non-kernel overhead around graph capture, compile workers, scheduling,
and refill behavior.

Expected E2E lift: `1-3%`.

Hard work required:

- cleanly prevent or shut down persistent Torch inductor compile workers after
  graph capture; an external `pkill` is not production quality;
- keep `cuda_graph_max_bs=32` and `max_running_requests=16` until new evidence
  says otherwise;
- validate only with the 64-request C8 output-token benchmark.

## 1,000 Tok/s Composition Math

One plausible path:

| Lever | Conservative lift |
|---|---:|
| DSv4 MoE microkernel/scheduler | 14% |
| Sparse MLA native b12x kernel | 6% |
| Communication fusion | 4% |
| BF16 small-GEMM fusion/runtime cleanup | 5% |

Composition:

```text
775.52 * 1.14 * 1.06 * 1.04 * 1.05 = 1024 output tok/s
```

This is plausible but not automatic. The MoE work is mandatory; without a real
MoE kernel/scheduler win, the remaining smaller slices are unlikely to reach
1,000 by themselves.

## Verification Before Promotion

A future change is only promotable if all of the following pass:

1. Focused unit or microbench correctness against the current b12x/serving
   output.
2. Focused latency win on the measured hot shape.
3. Full Docker image build with the change baked in.
4. Full model boot with the SM120 sparse decode patch installed.
5. Valid C8 output-token benchmark with 64 requests and 65,536 output tokens.
6. No broad local overlays or one-off container hacks.

The next promoted target is `>=1,000` output tok/s at C8 from a baked image.
