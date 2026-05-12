#!/usr/bin/env python3
"""Replay DSv4 normal-router top-k plus routed MoE under one CUDA graph.

This is a promotion filter for small front-end/router changes. It compares the
current compatibility path:

1. DSv4 sqrtsoftplus top-k with native routed scaling disabled.
2. Separate ``topk_weights * routed_scaling_factor`` copy.
3. B12X MoE with the production direct-micro cutoff.

against a candidate path:

1. DSv4 sqrtsoftplus top-k with native routed scaling enabled.
2. B12X MoE with optional direct-micro, tile, and scatter candidates.

The benchmark is intentionally synthetic but keeps the exact DSv4 TP4 routed
MoE shape: ``E=256, K=4096, N_tp=512, top_k=6``.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import json
import os
import pathlib
import statistics
import sys
from typing import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from benchmarks.benchmark_dsv4_moe import (
    Correctness,
    DSv4MoEShape,
    check_outputs,
    make_case,
)
from benchmarks.common import bench_cuda_graph, capture_cuda_graph, make_l2_flush_fn, require_sm120
from b12x.integration.tp_moe import allocate_tp_moe_workspace_pool, b12x_moe_fp4, clear_tp_moe_caches, get_tp_moe_debug_counters
from sglang.srt.layers.moe.topk import biased_topk_jit_kernel_impl


@dataclass
class TopKMoeMixResult:
    tokens: int
    routing_pattern: str
    active_experts: int
    max_routes_per_expert: int
    mean_routes_per_active_expert: float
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


@contextlib.contextmanager
def _env(name: str, value: str):
    old = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def _make_pattern_ids(args: argparse.Namespace, *, device: torch.device) -> torch.Tensor:
    tokens = int(args.tokens)
    topk = int(args.topk)
    experts = int(args.experts)
    token_slots = torch.arange(tokens, dtype=torch.int32, device=device)[:, None]
    topk_slots = torch.arange(topk, dtype=torch.int32, device=device)[None, :]
    if args.routing_pattern == "bucketed":
        return _make_bucketed_ids(args, device=device)
    if args.routing_pattern == "hot":
        ids = topk_slots.expand(tokens, topk)
    elif args.routing_pattern == "tile_hot":
        ids = (token_slots // int(args.routing_tile_tokens)) * topk + topk_slots
    elif args.routing_pattern == "hash_like":
        ids = (
            token_slots * int(args.routing_hash_stride)
            + topk_slots * int(args.routing_hash_delta)
            + int(args.seed)
        )
    elif args.routing_pattern == "random":
        logits = torch.randn(tokens, experts, dtype=torch.float32, device=device)
        return torch.topk(logits, k=topk, dim=-1).indices.to(torch.int32).contiguous()
    else:
        raise ValueError(f"unknown routing pattern: {args.routing_pattern}")
    return (ids % experts).to(torch.int32).contiguous()


def _make_bucketed_ids(args: argparse.Namespace, *, device: torch.device) -> torch.Tensor:
    tokens = int(args.tokens)
    topk = int(args.topk)
    experts = int(args.experts)
    active = int(args.bucketed_active_experts)
    max_routes = int(args.bucketed_max_routes_per_expert)
    total_routes = tokens * topk
    if active < topk:
        raise ValueError("--bucketed-active-experts must be at least topk")
    if active > min(experts, total_routes):
        raise ValueError("--bucketed-active-experts exceeds available experts/routes")
    if max_routes < 1 or max_routes > tokens:
        raise ValueError("--bucketed-max-routes-per-expert must be in [1, tokens]")
    if active * max_routes < total_routes:
        raise ValueError("bucketed active/max-routes cannot cover tokens * topk routes")

    counts = [1] * active
    counts[0] = min(max_routes, total_routes - active + 1)
    remaining = total_routes - sum(counts)
    idx = 1
    while remaining > 0:
        room = max_routes - counts[idx]
        add = min(room, remaining)
        counts[idx] += add
        remaining -= add
        idx = 1 + (idx % max(active - 1, 1))
    if max(counts) != max_routes:
        raise ValueError("requested max routes per expert is infeasible for this bucket")

    heap = [(-count, expert) for expert, count in enumerate(counts)]
    import heapq

    heapq.heapify(heap)
    rows: list[list[int]] = []
    for _ in range(tokens):
        picked: list[tuple[int, int]] = []
        row: list[int] = []
        for _ in range(topk):
            if not heap:
                raise ValueError("bucketed route construction exhausted experts")
            neg_count, expert = heapq.heappop(heap)
            row.append(expert)
            neg_count += 1
            if neg_count < 0:
                picked.append((neg_count, expert))
        rows.append(row)
        for item in picked:
            heapq.heappush(heap, item)
    return torch.tensor(rows, dtype=torch.int32, device=device)


def _routing_stats(topk_ids: torch.Tensor, experts: int) -> tuple[int, int, float]:
    counts = torch.bincount(topk_ids.reshape(-1).to(torch.int64), minlength=experts)
    active = int((counts > 0).sum().item())
    max_routes = int(counts.max().item()) if counts.numel() else 0
    mean_routes = float(topk_ids.numel() / active) if active else 0.0
    return active, max_routes, mean_routes


def _make_router_logits(args: argparse.Namespace, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(int(args.seed) + int(args.tokens) * 17)
    logits = torch.full(
        (args.tokens, args.experts),
        -20.0,
        dtype=torch.float32,
        device=device,
    )
    bias = torch.zeros((args.experts,), dtype=torch.float32, device=device)
    ids = _make_pattern_ids(args, device=device)
    if args.routing_pattern == "random":
        logits.normal_()
        return logits, bias
    slot_values = torch.linspace(30.0, 25.0, args.topk, dtype=torch.float32, device=device)
    logits.scatter_(1, ids.to(torch.int64), slot_values.expand(args.tokens, args.topk))
    return logits, bias


def _sequence(fn: Callable[[], torch.Tensor], repeats: int) -> Callable[[], torch.Tensor]:
    def launch() -> torch.Tensor:
        out = None
        for _ in range(repeats):
            out = fn()
        assert out is not None
        return out

    return launch


def _make_launch(
    args: argparse.Namespace,
    *,
    case,
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    output: torch.Tensor,
    topk_weights_buffer: torch.Tensor,
    topk_ids_buffer: torch.Tensor,
    direct_max_m: int,
    tile_mn: str | None,
    native_scaling: bool,
    static_vector_scatter: bool,
    static_vector_scatter_width16: bool,
) -> Callable[[], torch.Tensor]:
    workspace = allocate_tp_moe_workspace_pool()

    def launch() -> torch.Tensor:
        topk_weights, topk_ids = biased_topk_jit_kernel_impl(
            case.x,
            router_logits,
            correction_bias,
            args.topk,
            True,
            scoring_func="sqrtsoftplus",
            routed_scaling_factor=args.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=native_scaling,
        )
        if native_scaling:
            topk_weights_buffer.copy_(topk_weights)
        else:
            topk_weights_buffer.copy_(topk_weights * args.routed_scaling_factor)
        topk_ids_buffer.copy_(topk_ids)
        with contextlib.ExitStack() as stack:
            stack.enter_context(_env("B12X_DSV4_SILU_DIRECT", "1"))
            stack.enter_context(_env("B12X_MOE_DIRECT_MAX_M", str(direct_max_m)))
            if tile_mn is not None:
                stack.enter_context(_env("B12X_MOE_TILE_MN", tile_mn))
            if static_vector_scatter:
                stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER", "1"))
            if static_vector_scatter_width16:
                stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER_WIDTH16", "1"))
            return b12x_moe_fp4(
                case.x,
                case.a1_gscale,
                case.w1_fp4,
                case.w1_blockscale,
                case.w1_alphas,
                case.a2_gscale,
                case.w2_fp4,
                case.w2_blockscale,
                case.w2_alphas,
                topk_weights_buffer,
                topk_ids_buffer,
                workspace=workspace,
                output=output,
                input_scales_are_reciprocal=True,
                input_scales_static=True,
                activation="silu",
                quant_mode="nvfp4",
            )

    return launch


def _bench_sequence(
    fn: Callable[[], torch.Tensor],
    *,
    warmup: int,
    iters: int,
    l2_flush: Callable[[], None] | None,
) -> float:
    graph = capture_cuda_graph(fn, warmup=warmup)
    stats = bench_cuda_graph(graph, replays=iters, l2_flush=l2_flush)
    return float(statistics.median(stats["replay_us"]))


def run(args: argparse.Namespace) -> TopKMoeMixResult:
    device = require_sm120()
    torch.set_grad_enabled(False)
    shape = DSv4MoEShape(
        tokens=args.tokens,
        experts=args.experts,
        hidden=args.hidden,
        intermediate_tp=args.intermediate_tp,
        topk=args.topk,
    )
    case_args = argparse.Namespace(**vars(args))
    if args.routing_pattern == "bucketed":
        # ``make_case`` creates placeholder top-k tensors that this benchmark
        # overwrites after router replay. Keep case construction independent of
        # trace-bucket routing patterns.
        case_args.routing_pattern = "hot"
    case = make_case(shape, args=case_args, device=device)
    router_logits, correction_bias = _make_router_logits(args, device=device)
    baseline_output = torch.empty_like(case.x)
    candidate_output = torch.empty_like(case.x)
    baseline_topk_weights = torch.empty((args.tokens, args.topk), dtype=torch.float32, device=device)
    candidate_topk_weights = torch.empty_like(baseline_topk_weights)
    baseline_topk_ids = torch.empty((args.tokens, args.topk), dtype=torch.int32, device=device)
    candidate_topk_ids = torch.empty_like(baseline_topk_ids)

    clear_tp_moe_caches()
    baseline_one = _make_launch(
        args,
        case=case,
        router_logits=router_logits,
        correction_bias=correction_bias,
        output=baseline_output,
        topk_weights_buffer=baseline_topk_weights,
        topk_ids_buffer=baseline_topk_ids,
        direct_max_m=args.baseline_direct_max_m,
        tile_mn=None,
        native_scaling=False,
        static_vector_scatter=False,
        static_vector_scatter_width16=False,
    )
    candidate_one = _make_launch(
        args,
        case=case,
        router_logits=router_logits,
        correction_bias=correction_bias,
        output=candidate_output,
        topk_weights_buffer=candidate_topk_weights,
        topk_ids_buffer=candidate_topk_ids,
        direct_max_m=args.candidate_direct_max_m,
        tile_mn=args.candidate_tile_mn,
        native_scaling=True,
        static_vector_scatter=args.candidate_static_vector_scatter,
        static_vector_scatter_width16=args.candidate_static_vector_scatter_width16,
    )

    baseline_one()
    clear_tp_moe_caches()
    candidate_one()
    torch.cuda.synchronize()
    if not torch.equal(baseline_topk_ids, candidate_topk_ids):
        raise AssertionError("native scaling changed topk_ids")
    torch.testing.assert_close(baseline_topk_weights, candidate_topk_weights, rtol=1e-5, atol=1e-6)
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
    baseline_median_us = _bench_sequence(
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
    candidate_median_us = _bench_sequence(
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
    active_experts, max_routes_per_expert, mean_routes_per_active_expert = _routing_stats(
        baseline_topk_ids,
        args.experts,
    )
    return TopKMoeMixResult(
        tokens=args.tokens,
        routing_pattern=args.routing_pattern,
        active_experts=active_experts,
        max_routes_per_expert=max_routes_per_expert,
        mean_routes_per_active_expert=mean_routes_per_active_expert,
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
        choices=("random", "tile_hot", "hot", "hash_like", "bucketed"),
        default="hot",
    )
    parser.add_argument("--routing-tile-tokens", type=int, default=4)
    parser.add_argument("--routing-hash-stride", type=int, default=131)
    parser.add_argument("--routing-hash-delta", type=int, default=17)
    parser.add_argument(
        "--bucketed-active-experts",
        type=int,
        default=22,
        help="For --routing-pattern=bucketed, number of active experts to synthesize.",
    )
    parser.add_argument(
        "--bucketed-max-routes-per-expert",
        type=int,
        default=5,
        help="For --routing-pattern=bucketed, exact maximum routes assigned to one expert.",
    )
    parser.add_argument("--repeats", type=int, default=43)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-tp", type=int, default=512)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260511)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--block-scale", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--routed-scaling-factor", type=float, default=1.5)
    parser.add_argument("--baseline-direct-max-m", type=int, default=8)
    parser.add_argument("--candidate-direct-max-m", type=int, default=15)
    parser.add_argument(
        "--candidate-tile-mn",
        type=str,
        default=None,
        help="Set B12X_MOE_TILE_MN only for the candidate MoE static leg, e.g. 64x128.",
    )
    parser.add_argument(
        "--candidate-static-vector-scatter",
        action="store_true",
        help="Set B12X_STATIC_VECTOR_SCATTER=1 only for the candidate MoE static leg.",
    )
    parser.add_argument(
        "--candidate-static-vector-scatter-width16",
        action="store_true",
        help=(
            "With --candidate-static-vector-scatter, set "
            "B12X_STATIC_VECTOR_SCATTER_WIDTH16=1 only for the candidate MoE leg."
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
        "DSv4 top-k + MoE mix graph replay | "
        f"M={result.tokens} route={result.routing_pattern} repeats={result.repeats} "
        f"activeE={result.active_experts} maxR={result.max_routes_per_expert} "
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
