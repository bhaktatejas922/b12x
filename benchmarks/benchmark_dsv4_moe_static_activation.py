#!/usr/bin/env python3
"""Benchmark the current DSv4 static MoE path with FC2 disabled.

This is a benchmark-only diagnostic for the grouped-FC2 split plan. It times
the real compact-static route setup, input quantization, FC1 gate/up, SiLU, and
activation quantization while skipping FC2 and output scatter. It also reports
benchmark-only FC1-only and route/input-only lanes. The output is intentionally
invalid for all skip lanes; use this only to budget candidate splits before
writing production dispatch.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pathlib
import statistics
import sys
from dataclasses import asdict, dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from benchmarks.common import bench_cuda_graph, capture_cuda_graph, make_l2_flush_fn, require_sm120
from benchmarks.benchmark_dsv4_moe import DSv4MoEShape, make_case
from b12x.integration.tp_moe import allocate_tp_moe_workspace_pool, b12x_moe_fp4, clear_tp_moe_caches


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


def _maybe_env(stack: contextlib.ExitStack, name: str, value: str | None) -> None:
    if value is not None:
        stack.enter_context(_env(name, value))


@dataclass(frozen=True)
class Timing:
    median_us: float
    min_us: float
    p90_us: float


@dataclass(frozen=True)
class Row:
    tokens: int
    active_experts: int
    full_moe: Timing
    activation_only: Timing
    fc1_only: Timing
    gate_fc1_only: Timing
    route_input_only: Timing
    full_vs_activation_speedup: float
    activation_quant_median_us: float
    up_fc1_median_us: float
    fc1_compute_median_us: float


def _summarize(values: list[float]) -> Timing:
    ordered = sorted(values)
    p90_idx = min(len(ordered) - 1, math.ceil(0.90 * len(ordered)) - 1)
    return Timing(
        median_us=statistics.median(ordered),
        min_us=ordered[0],
        p90_us=ordered[p90_idx],
    )


def _time_graph(fn, *, warmup: int, iters: int, l2_flush) -> Timing:
    graph = capture_cuda_graph(fn, warmup=warmup)
    stats = bench_cuda_graph(graph, replays=iters, l2_flush=l2_flush)
    return _summarize(stats["replay_us"])


def _make_launch(
    *,
    tokens: int,
    args: argparse.Namespace,
    device: torch.device,
    skip_fc2: bool,
    skip_activation_quant: bool = False,
    skip_fc1: bool = False,
    skip_up_fc1: bool = False,
):
    shape = DSv4MoEShape(
        tokens=tokens,
        experts=args.experts,
        hidden=args.hidden,
        intermediate_tp=args.intermediate_tp,
        topk=args.topk,
    )
    case = make_case(shape, args=args, device=device)
    output = torch.empty_like(case.x)
    workspace = allocate_tp_moe_workspace_pool()

    def launch():
        with contextlib.ExitStack() as stack:
            stack.enter_context(_env("B12X_DSV4_SILU_DIRECT", "1"))
            stack.enter_context(_env("B12X_MOE_DIRECT_MAX_M", str(args.direct_max_m)))
            stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER", "1"))
            stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER_WIDTH16", "1"))
            stack.enter_context(_env("B12X_DSV4_EXACT_MAX_ROWS_PER_EXPERT", "token"))
            _maybe_env(stack, "B12X_MOE_TILE_MN", args.candidate_tile_mn)
            if args.candidate_static_exact_mma_m_tiles:
                stack.enter_context(_env("B12X_STATIC_EXACT_MMA_M_TILES", "1"))
            if args.candidate_static_share_gated_smem:
                stack.enter_context(_env("B12X_STATIC_SHARE_GATED_SMEM", "1"))
            if args.candidate_static_mma_regs is not None:
                stack.enter_context(_env("B12X_STATIC_MMA_REGS", str(args.candidate_static_mma_regs)))
            if skip_fc2:
                stack.enter_context(_env("B12X_STATIC_SKIP_FC2", "1"))
                stack.enter_context(_env("B12X_BENCHMARK_UNSAFE_SKIP_FC2", "1"))
            if skip_activation_quant:
                stack.enter_context(_env("B12X_STATIC_SKIP_ACTIVATION_QUANT", "1"))
                stack.enter_context(_env("B12X_BENCHMARK_UNSAFE_SKIP_ACTIVATION_QUANT", "1"))
            if skip_fc1:
                stack.enter_context(_env("B12X_STATIC_SKIP_FC1", "1"))
                stack.enter_context(_env("B12X_BENCHMARK_UNSAFE_SKIP_FC1", "1"))
            if skip_up_fc1:
                stack.enter_context(_env("B12X_STATIC_SKIP_UP_FC1", "1"))
                stack.enter_context(_env("B12X_BENCHMARK_UNSAFE_SKIP_UP_FC1", "1"))
            return b12x_moe_fp4(
                *case.args(),
                workspace=workspace,
                output=output,
                input_scales_are_reciprocal=True,
                input_scales_static=False,
                activation="silu",
                quant_mode="nvfp4",
            )

    return launch


def benchmark_shape(tokens: int, *, args: argparse.Namespace, device: torch.device, l2_flush) -> Row:
    clear_tp_moe_caches()
    full_launch = _make_launch(tokens=tokens, args=args, device=device, skip_fc2=False)
    full_launch()
    torch.cuda.synchronize()
    full = _time_graph(full_launch, warmup=args.warmup, iters=args.iters, l2_flush=l2_flush)

    clear_tp_moe_caches()
    activation_launch = _make_launch(
        tokens=tokens,
        args=args,
        device=device,
        skip_fc2=True,
    )
    activation_launch()
    torch.cuda.synchronize()
    activation = _time_graph(
        activation_launch,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )

    clear_tp_moe_caches()
    fc1_launch = _make_launch(
        tokens=tokens,
        args=args,
        device=device,
        skip_fc2=True,
        skip_activation_quant=True,
    )
    fc1_launch()
    torch.cuda.synchronize()
    fc1 = _time_graph(
        fc1_launch,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )

    clear_tp_moe_caches()
    gate_fc1_launch = _make_launch(
        tokens=tokens,
        args=args,
        device=device,
        skip_fc2=True,
        skip_activation_quant=True,
        skip_up_fc1=True,
    )
    gate_fc1_launch()
    torch.cuda.synchronize()
    gate_fc1 = _time_graph(
        gate_fc1_launch,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )

    clear_tp_moe_caches()
    route_input_launch = _make_launch(
        tokens=tokens,
        args=args,
        device=device,
        skip_fc2=True,
        skip_activation_quant=True,
        skip_fc1=True,
    )
    route_input_launch()
    torch.cuda.synchronize()
    route_input = _time_graph(
        route_input_launch,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )
    return Row(
        tokens=tokens,
        active_experts=args.routing_active_experts,
        full_moe=full,
        activation_only=activation,
        fc1_only=fc1,
        gate_fc1_only=gate_fc1,
        route_input_only=route_input,
        full_vs_activation_speedup=full.median_us / activation.median_us,
        activation_quant_median_us=max(0.0, activation.median_us - fc1.median_us),
        up_fc1_median_us=max(0.0, fc1.median_us - gate_fc1.median_us),
        fc1_compute_median_us=max(0.0, fc1.median_us - route_input.median_us),
    )


def write_tsv(path: pathlib.Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = (
        "tokens",
        "active_experts",
        "full_moe_median_us",
        "activation_only_median_us",
        "fc1_only_median_us",
        "gate_fc1_only_median_us",
        "route_input_only_median_us",
        "activation_quant_median_us",
        "up_fc1_median_us",
        "fc1_compute_median_us",
        "full_vs_activation_speedup",
    )
    lines = ["\t".join(headers)]
    for row in rows:
        lines.append(
            "\t".join(
                (
                    str(row.tokens),
                    str(row.active_experts),
                    f"{row.full_moe.median_us:.3f}",
                    f"{row.activation_only.median_us:.3f}",
                    f"{row.fc1_only.median_us:.3f}",
                    f"{row.gate_fc1_only.median_us:.3f}",
                    f"{row.route_input_only.median_us:.3f}",
                    f"{row.activation_quant_median_us:.3f}",
                    f"{row.up_fc1_median_us:.3f}",
                    f"{row.fc1_compute_median_us:.3f}",
                    f"{row.full_vs_activation_speedup:.6f}",
                )
            )
        )
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[40, 48, 56, 64])
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-tp", type=int, default=512)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--routing-pattern", default="active_pool")
    parser.add_argument("--routing-active-experts", type=int, default=16)
    parser.add_argument("--routing-tile-tokens", type=int, default=4)
    parser.add_argument("--routing-hash-stride", type=int, default=131)
    parser.add_argument("--routing-hash-delta", type=int, default=17)
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--block-scale", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--direct-max-m", type=int, default=8)
    parser.add_argument("--candidate-tile-mn", default=None)
    parser.add_argument("--candidate-static-exact-mma-m-tiles", action="store_true")
    parser.add_argument("--candidate-static-share-gated-smem", action="store_true")
    parser.add_argument("--candidate-static-mma-regs", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--flush-l2", action="store_true", dest="flush_l2", default=False)
    parser.add_argument("--no-flush-l2", action="store_false", dest="flush_l2")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--tsv-output", type=pathlib.Path, default=None)
    return parser.parse_args()


def print_row(row: Row) -> None:
    print(
        f"M={row.tokens:>2} "
        f"full={row.full_moe.median_us:8.1f}us "
        f"activation={row.activation_only.median_us:8.1f}us "
        f"fc1={row.fc1_only.median_us:8.1f}us "
        f"gate_fc1={row.gate_fc1_only.median_us:8.1f}us "
        f"route_input={row.route_input_only.median_us:8.1f}us "
        f"act_quant={row.activation_quant_median_us:6.1f}us "
        f"up_fc1={row.up_fc1_median_us:6.1f}us "
        f"fc1_compute={row.fc1_compute_median_us:6.1f}us "
        f"speedup={row.full_vs_activation_speedup:5.3f}x"
    )


def main() -> int:
    args = parse_args()
    device = require_sm120()
    torch.set_grad_enabled(False)
    l2_flush = make_l2_flush_fn(args.flush_l2, args.l2_flush_bytes)
    rows = [benchmark_shape(tokens, args=args, device=device, l2_flush=l2_flush) for tokens in args.batch_sizes]
    for row in rows:
        print_row(row)
    payload = {
        "benchmark": "dsv4_moe_static_activation_only_skip_fc2",
        "args": {
            key: str(value) if isinstance(value, pathlib.Path) else value
            for key, value in vars(args).items()
        },
        "notes": (
            "Activation-only uses B12X_STATIC_SKIP_FC2=1 with "
            "B12X_BENCHMARK_UNSAFE_SKIP_FC2=1. Output is intentionally invalid; "
            "fc1_only additionally uses B12X_STATIC_SKIP_ACTIVATION_QUANT=1 with "
            "B12X_BENCHMARK_UNSAFE_SKIP_ACTIVATION_QUANT=1. route_input_only "
            "also uses B12X_STATIC_SKIP_FC1=1 with "
            "B12X_BENCHMARK_UNSAFE_SKIP_FC1=1. gate_fc1_only uses "
            "B12X_STATIC_SKIP_UP_FC1=1 with "
            "B12X_BENCHMARK_UNSAFE_SKIP_UP_FC1=1 to estimate the up-FC1 "
            "budget. This is a phase-budget diagnostic only."
        ),
        "rows": [asdict(row) for row in rows],
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))
    if args.tsv_output is not None:
        write_tsv(args.tsv_output, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
