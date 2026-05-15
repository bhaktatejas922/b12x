#!/usr/bin/env python3
"""Replay a repeated DSv4 TP4 MoE decode mix under one CUDA graph.

This is a promotion filter, not a serving benchmark. It estimates whether a
small per-call MoE change is large enough to justify a full TP4 SGLang run by
capturing a fixed sequence of same-shape DSv4 MoE launches in one process.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import pathlib
import statistics
import sys
from typing import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from benchmarks.benchmark_dsv4_moe import (
    Correctness,
    DSv4MoECase,
    DSv4MoEShape,
    check_outputs,
    make_case,
    make_launch,
    summarize_us,
)
from benchmarks.common import capture_cuda_graph, bench_cuda_graph, make_l2_flush_fn, require_sm120
from b12x.integration.tp_moe import clear_tp_moe_caches, get_tp_moe_debug_counters


@dataclass
class MixResult:
    tokens: int
    routing_pattern: str
    repeats: int
    baseline_direct_max_m: int
    candidate_direct_max_m: int
    candidate_tile_mn: str | None
    candidate_static_vector_scatter: bool
    candidate_static_vector_scatter_width16: bool
    baseline_median_us: float
    candidate_median_us: float
    speedup: float
    per_call_baseline_us: float
    per_call_candidate_us: float
    correctness: Correctness
    baseline_micro_hits: int
    candidate_micro_hits: int
    passed: bool


def _sequence(fn: Callable[[], torch.Tensor], repeats: int) -> Callable[[], torch.Tensor]:
    def launch() -> torch.Tensor:
        out = None
        for _ in range(repeats):
            out = fn()
        assert out is not None
        return out

    return launch


def _make_one_launch(
    case: DSv4MoECase,
    *,
    direct_max_m: int,
    tile_mn: str | None,
    static_vector_scatter: bool,
    static_vector_scatter_width16: bool,
    output: torch.Tensor,
) -> Callable[[], torch.Tensor]:
    return make_launch(
        case,
        direct=True,
        output=output,
        quant_mode="nvfp4",
        direct_max_m=direct_max_m,
        candidate_tile_mn=tile_mn,
        candidate_static_max_active_clusters=None,
        candidate_scalar_a1_gscale=False,
        candidate_disable_dsv4_direct=False,
        candidate_static_cutover_pairs=None,
        candidate_exact_max_rows_per_expert=None,
        candidate_static_vector_scatter=static_vector_scatter,
        candidate_static_vector_scatter_width16=static_vector_scatter_width16,
        candidate_static_share_gated_smem=False,
        candidate_static_mma_regs=None,
        candidate_static_exact_mma_m_tiles=False,
        candidate_dsv4_small_m_tile=False,
        candidate_dsv4_hot_token_reduce=False,
        candidate_static_scatter_last_slice_only=False,
        candidate_dynamic_backend=None,
        tp_size=4,
        tp_rank=0,
    )


def _bench_sequence(
    fn: Callable[[], torch.Tensor],
    *,
    warmup: int,
    iters: int,
    l2_flush: Callable[[], None] | None,
) -> tuple[float, list[float]]:
    graph = capture_cuda_graph(fn, warmup=warmup)
    stats = bench_cuda_graph(graph, replays=iters, l2_flush=l2_flush)
    timing = summarize_us(stats["replay_us"])
    return timing.median_us, stats["replay_us"]


def run(args: argparse.Namespace) -> MixResult:
    device = require_sm120()
    torch.set_grad_enabled(False)
    shape = DSv4MoEShape(
        tokens=args.tokens,
        experts=args.experts,
        hidden=args.hidden,
        intermediate_tp=args.intermediate_tp,
        topk=args.topk,
    )
    case = make_case(shape, args=args, device=device)
    baseline_output = torch.empty_like(case.x)
    candidate_output = torch.empty_like(case.x)

    clear_tp_moe_caches()
    baseline_one = _make_one_launch(
        case,
        direct_max_m=args.baseline_direct_max_m,
        tile_mn=None,
        static_vector_scatter=False,
        static_vector_scatter_width16=False,
        output=baseline_output,
    )
    candidate_one = _make_one_launch(
        case,
        direct_max_m=args.candidate_direct_max_m,
        tile_mn=args.candidate_tile_mn,
        static_vector_scatter=args.candidate_static_vector_scatter,
        static_vector_scatter_width16=args.candidate_static_vector_scatter_width16,
        output=candidate_output,
    )

    baseline_one()
    clear_tp_moe_caches()
    candidate_one()
    torch.cuda.synchronize()
    correctness = check_outputs(
        baseline_output,
        candidate_output,
        cosine_threshold=args.cosine_threshold,
        max_abs_threshold=args.max_abs_threshold,
    )

    l2_flush = make_l2_flush_fn(args.flush_l2, args.l2_flush_bytes)
    baseline_seq = _sequence(baseline_one, args.repeats)
    candidate_seq = _sequence(candidate_one, args.repeats)

    clear_tp_moe_caches()
    baseline_seq()
    torch.cuda.synchronize()
    counters_before = get_tp_moe_debug_counters()
    baseline_median_us, _ = _bench_sequence(
        baseline_seq,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )
    counters_after_baseline = get_tp_moe_debug_counters()

    clear_tp_moe_caches()
    candidate_seq()
    torch.cuda.synchronize()
    counters_before_candidate = get_tp_moe_debug_counters()
    candidate_median_us, _ = _bench_sequence(
        candidate_seq,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )
    counters_after_candidate = get_tp_moe_debug_counters()

    baseline_micro_hits = (
        counters_after_baseline["micro_direct_launch_hits"]
        - counters_before["micro_direct_launch_hits"]
    )
    candidate_micro_hits = (
        counters_after_candidate["micro_direct_launch_hits"]
        - counters_before_candidate["micro_direct_launch_hits"]
    )
    speedup = baseline_median_us / candidate_median_us
    return MixResult(
        tokens=args.tokens,
        routing_pattern=args.routing_pattern,
        repeats=args.repeats,
        baseline_direct_max_m=args.baseline_direct_max_m,
        candidate_direct_max_m=args.candidate_direct_max_m,
        candidate_tile_mn=args.candidate_tile_mn,
        candidate_static_vector_scatter=args.candidate_static_vector_scatter,
        candidate_static_vector_scatter_width16=args.candidate_static_vector_scatter_width16,
        baseline_median_us=baseline_median_us,
        candidate_median_us=candidate_median_us,
        speedup=speedup,
        per_call_baseline_us=baseline_median_us / args.repeats,
        per_call_candidate_us=candidate_median_us / args.repeats,
        correctness=correctness,
        baseline_micro_hits=baseline_micro_hits,
        candidate_micro_hits=candidate_micro_hits,
        passed=(
            correctness.passed
            and (
                candidate_micro_hits > baseline_micro_hits
                or args.candidate_static_vector_scatter
            )
            and speedup >= args.min_speedup
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=15)
    parser.add_argument(
        "--routing-pattern",
        choices=("random", "sequential", "tile_hot", "hot", "hash_like"),
        default="hot",
    )
    parser.add_argument("--routing-tile-tokens", type=int, default=4)
    parser.add_argument("--routing-hash-stride", type=int, default=131)
    parser.add_argument("--routing-hash-delta", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=43)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-tp", type=int, default=512)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260511)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--block-scale", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--baseline-direct-max-m", type=int, default=8)
    parser.add_argument("--candidate-direct-max-m", type=int, default=15)
    parser.add_argument(
        "--candidate-tile-mn",
        type=str,
        default=None,
        help="Set B12X_MOE_TILE_MN only for the candidate static leg, e.g. 64x128.",
    )
    parser.add_argument(
        "--candidate-static-vector-scatter",
        action="store_true",
        help="Set B12X_STATIC_VECTOR_SCATTER=1 only for the candidate static leg.",
    )
    parser.add_argument(
        "--candidate-static-vector-scatter-width16",
        action="store_true",
        help=(
            "With --candidate-static-vector-scatter, set "
            "B12X_STATIC_VECTOR_SCATTER_WIDTH16=1 only for the candidate leg."
        ),
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--cosine-threshold", type=float, default=0.999)
    parser.add_argument("--max-abs-threshold", type=float, default=512.0)
    parser.add_argument("--min-speedup", type=float, default=1.10)
    parser.add_argument("--flush-l2", action="store_true", default=True)
    parser.add_argument("--no-flush-l2", action="store_false", dest="flush_l2")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run(args)
    print(
        "DSv4 MoE mix graph replay | "
        f"M={result.tokens} route={result.routing_pattern} repeats={result.repeats} "
        f"baseline_max_m={result.baseline_direct_max_m} "
        f"candidate_max_m={result.candidate_direct_max_m} "
        f"candidate_tile_mn={result.candidate_tile_mn} "
        f"candidate_vecscatter={result.candidate_static_vector_scatter} "
        f"candidate_vecscatter_width16={result.candidate_static_vector_scatter_width16}"
    )
    print(
        f"baseline={result.baseline_median_us:.1f}us "
        f"candidate={result.candidate_median_us:.1f}us "
        f"speedup={result.speedup:.3f}x "
        f"per_call={result.per_call_baseline_us:.2f}->{result.per_call_candidate_us:.2f}us "
        f"micro_hits={result.baseline_micro_hits}->{result.candidate_micro_hits} "
        f"cos={result.correctness.cosine:.6f} "
        f"max_abs={result.correctness.max_abs:.3f} "
        f"pass={result.passed}"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(asdict(result), indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.output}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
