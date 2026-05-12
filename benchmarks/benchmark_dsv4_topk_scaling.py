#!/usr/bin/env python3
"""Benchmark DSv4 sqrtsoftplus top-k routed-scaling placement.

The current DSv4 serving workaround clears
``apply_routed_scaling_factor_on_output`` before top-k selection, then applies
``topk_weights * routed_scaling_factor`` as a separate tensor op. SGLang's
DSv4 sqrtsoftplus top-k kernels already accept the scaling flag, so this
microbench compares the workaround against native in-kernel scaling under CUDA
graph replay.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from benchmarks.common import bench_cuda_graph, capture_cuda_graph, make_l2_flush_fn, require_sm120
from sglang.srt.layers.moe.topk import biased_topk_jit_kernel_impl


@dataclass
class TopKScalingRow:
    tokens: int
    workaround_median_us: float
    native_median_us: float
    speedup: float
    max_abs: float
    ids_match: bool
    passed: bool


def _median_us(values: list[float]) -> float:
    return float(statistics.median(values))


def benchmark_tokens(args: argparse.Namespace, tokens: int) -> TopKScalingRow:
    hidden = torch.empty((tokens, args.hidden), device="cuda", dtype=torch.bfloat16)
    logits = torch.randn((tokens, args.experts), device="cuda", dtype=torch.float32)
    correction_bias = torch.randn((args.experts,), device="cuda", dtype=torch.float32)
    workaround_weights = torch.empty((tokens, args.topk), device="cuda", dtype=torch.float32)
    workaround_ids = torch.empty((tokens, args.topk), device="cuda", dtype=torch.int32)
    native_weights = torch.empty((tokens, args.topk), device="cuda", dtype=torch.float32)
    native_ids = torch.empty((tokens, args.topk), device="cuda", dtype=torch.int32)

    def workaround() -> None:
        weights, ids = biased_topk_jit_kernel_impl(
            hidden,
            logits,
            correction_bias,
            args.topk,
            True,
            scoring_func="sqrtsoftplus",
            routed_scaling_factor=args.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=False,
        )
        workaround_weights.copy_(weights * args.routed_scaling_factor)
        workaround_ids.copy_(ids)

    def native() -> None:
        weights, ids = biased_topk_jit_kernel_impl(
            hidden,
            logits,
            correction_bias,
            args.topk,
            True,
            scoring_func="sqrtsoftplus",
            routed_scaling_factor=args.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=True,
        )
        native_weights.copy_(weights)
        native_ids.copy_(ids)

    workaround()
    native()
    torch.cuda.synchronize()
    ids_match = bool(torch.equal(workaround_ids, native_ids))
    max_abs = float((workaround_weights - native_weights).abs().max().item())

    l2_flush = make_l2_flush_fn(args.flush_l2, args.l2_flush_bytes)
    workaround_graph = capture_cuda_graph(workaround, warmup=args.warmup)
    native_graph = capture_cuda_graph(native, warmup=args.warmup)
    workaround_us = _median_us(
        bench_cuda_graph(workaround_graph, replays=args.iters, l2_flush=l2_flush)["replay_us"]
    )
    native_us = _median_us(
        bench_cuda_graph(native_graph, replays=args.iters, l2_flush=l2_flush)["replay_us"]
    )
    speedup = workaround_us / native_us
    return TopKScalingRow(
        tokens=tokens,
        workaround_median_us=workaround_us,
        native_median_us=native_us,
        speedup=speedup,
        max_abs=max_abs,
        ids_match=ids_match,
        passed=ids_match and max_abs <= args.max_abs_threshold and speedup >= args.min_speedup,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[6, 15, 16, 32])
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--routed-scaling-factor", type=float, default=1.5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--flush-l2", action="store_true", default=True)
    parser.add_argument("--no-flush-l2", action="store_false", dest="flush_l2")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--max-abs-threshold", type=float, default=1e-5)
    parser.add_argument("--min-speedup", type=float, default=1.0)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_sm120()
    torch.set_grad_enabled(False)
    rows = [benchmark_tokens(args, tokens) for tokens in args.batch_sizes]
    for row in rows:
        print(
            f"M={row.tokens:>2} "
            f"workaround={row.workaround_median_us:8.2f}us "
            f"native={row.native_median_us:8.2f}us "
            f"speedup={row.speedup:.3f}x "
            f"max_abs={row.max_abs:.3g} "
            f"ids_match={row.ids_match} pass={row.passed}"
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "benchmark": "dsv4_sqrtsoftplus_topk_native_scaling",
                    "args": {
                        key: str(value) if isinstance(value, pathlib.Path) else value
                        for key, value in vars(args).items()
                    },
                    "rows": [asdict(row) for row in rows],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        print(f"wrote {args.output}")
    return 0 if all(row.passed for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
