#!/usr/bin/env python3
"""Check whether padded DSv4 MoE graph-capacity rows are inert.

DSv4 speculative draft graphs can replay at a bucket capacity larger than the
currently selected live rows. B12X MoE receives only tensors, so this benchmark
compares an active-only launch with a capacity launch whose first active rows
are identical and whose tail rows are intended to be inert.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import statistics
import sys
from dataclasses import asdict, dataclass, replace
from typing import Iterator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from benchmarks.common import require_sm120
from b12x.cute.fp4 import swizzle_block_scale
from b12x.integration.tp_moe import (
    allocate_tp_moe_workspace_pool,
    b12x_moe_fp4,
    clear_tp_moe_caches,
    get_tp_moe_debug_counters,
)


@dataclass
class Metrics:
    max_abs: float
    mean_abs: float
    rmse: float
    cosine: float
    active_norm: float
    capacity_norm: float
    padded_norm: float
    finite: bool


@dataclass
class RoutingInvariants:
    implementation: str | None
    expected_routed_rows: int
    row_count_sum: int | None
    active_expert_count: int | None
    routed_rows_capacity: int | None
    padded_output_norm: float
    row_count_matches: bool | None
    row_count_applicable: bool
    padded_output_zero: bool


@dataclass
class Result:
    active: int
    capacity: int
    experts: int
    hidden: int
    intermediate_tp: int
    topk: int
    pad_input_mode: str
    pad_route_mode: str
    pad_weight_mode: str
    mask_padded_topk: bool
    force_dynamic: bool
    metrics: Metrics
    routing_invariants: RoutingInvariants
    active_median_us: float
    capacity_median_us: float
    counters: dict[str, int]
    passed: bool


@contextlib.contextmanager
def env_overrides(values: dict[str, str]) -> Iterator[None]:
    old = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def make_scale_storage(
    experts: int,
    rows: int,
    cols: int,
    *,
    device: torch.device,
    value: float,
) -> torch.Tensor:
    scale = torch.full(
        (experts, rows, cols // 16),
        value,
        dtype=torch.float32,
        device=device,
    ).to(torch.float8_e4m3fn)
    return swizzle_block_scale(scale)


def counter_delta(before: dict[str, object], after: dict[str, object]) -> dict[str, int]:
    delta: dict[str, int] = {}
    for key, value in after.items():
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        old = before.get(key, 0)
        if isinstance(old, int) and not isinstance(old, bool):
            delta[key] = int(value) - int(old)
    return delta


def median_us(values: list[float]) -> float:
    return statistics.median(sorted(values))


def make_case(args: argparse.Namespace, *, device: torch.device) -> dict[str, torch.Tensor]:
    torch.manual_seed(args.seed)
    x_active = (
        torch.randn(args.active, args.hidden, dtype=torch.float32, device=device)
        * float(args.activation_scale)
    ).to(torch.bfloat16)
    pad_rows = args.capacity - args.active
    if args.pad_input_mode == "zero":
        x_pad = torch.zeros(pad_rows, args.hidden, dtype=torch.bfloat16, device=device)
    elif args.pad_input_mode == "duplicate":
        repeats = (pad_rows + args.active - 1) // args.active
        x_pad = x_active.repeat((repeats, 1))[:pad_rows].contiguous()
    else:
        x_pad = (
            torch.randn(pad_rows, args.hidden, dtype=torch.float32, device=device)
            * float(args.activation_scale)
        ).to(torch.bfloat16)
    x_capacity = torch.cat((x_active, x_pad), dim=0).contiguous()

    logits = torch.randn(args.active, args.experts, dtype=torch.float32, device=device)
    topk_active = (
        torch.topk(logits, k=args.topk, dim=-1)
        .indices.to(torch.int32)
        .contiguous()
    )
    weight_logits = torch.randn(args.active, args.topk, dtype=torch.float32, device=device)
    weights_active = torch.softmax(weight_logits, dim=-1).contiguous()

    if args.pad_route_mode == "zero":
        topk_pad = torch.zeros(pad_rows, args.topk, dtype=torch.int32, device=device)
    elif args.pad_route_mode == "duplicate":
        repeats = (pad_rows + args.active - 1) // args.active
        topk_pad = topk_active.repeat((repeats, 1))[:pad_rows].contiguous()
    else:
        pad_logits = torch.randn(pad_rows, args.experts, dtype=torch.float32, device=device)
        topk_pad = (
            torch.topk(pad_logits, k=args.topk, dim=-1)
            .indices.to(torch.int32)
            .contiguous()
        )

    if args.pad_weight_mode == "zero":
        weights_pad = torch.zeros(pad_rows, args.topk, dtype=torch.float32, device=device)
    elif args.pad_weight_mode == "duplicate":
        repeats = (pad_rows + args.active - 1) // args.active
        weights_pad = weights_active.repeat((repeats, 1))[:pad_rows].contiguous()
    else:
        pad_weight_logits = torch.randn(pad_rows, args.topk, dtype=torch.float32, device=device)
        weights_pad = torch.softmax(pad_weight_logits, dim=-1).contiguous()

    topk_capacity = torch.cat((topk_active, topk_pad), dim=0).contiguous()
    weights_capacity = torch.cat((weights_active, weights_pad), dim=0).contiguous()
    if args.mask_padded_topk and pad_rows > 0:
        topk_capacity[args.active:, :].fill_(0)
        weights_capacity[args.active:, :].fill_(0.0)

    w1_fp4 = torch.randint(
        0,
        256,
        (args.experts, 2 * args.intermediate_tp, args.hidden // 2),
        dtype=torch.uint8,
        device=device,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (args.experts, args.hidden, args.intermediate_tp // 2),
        dtype=torch.uint8,
        device=device,
    )
    return {
        "x_active": x_active,
        "x_capacity": x_capacity,
        "topk_active": topk_active,
        "topk_capacity": topk_capacity,
        "weights_active": weights_active,
        "weights_capacity": weights_capacity,
        "a1_gscale": torch.ones(args.experts, dtype=torch.float32, device=device),
        "w1_fp4": w1_fp4,
        "w1_blockscale": make_scale_storage(
            args.experts,
            2 * args.intermediate_tp,
            args.hidden,
            device=device,
            value=args.block_scale,
        ),
        "w1_alphas": torch.full((args.experts,), args.alpha, dtype=torch.float32, device=device),
        "a2_gscale": torch.ones(args.experts, dtype=torch.float32, device=device),
        "w2_fp4": w2_fp4,
        "w2_blockscale": make_scale_storage(
            args.experts,
            args.hidden,
            args.intermediate_tp,
            device=device,
            value=args.block_scale,
        ),
        "w2_alphas": torch.full((args.experts,), args.alpha, dtype=torch.float32, device=device),
    }


def launch(
    case: dict[str, torch.Tensor],
    *,
    x_name: str,
    topk_name: str,
    weights_name: str,
    output: torch.Tensor,
    workspace,
) -> torch.Tensor:
    return b12x_moe_fp4(
        case[x_name],
        case["a1_gscale"],
        case["w1_fp4"],
        case["w1_blockscale"],
        case["w1_alphas"],
        case["a2_gscale"],
        case["w2_fp4"],
        case["w2_blockscale"],
        case["w2_alphas"],
        case[weights_name],
        case[topk_name],
        workspace=workspace,
        output=output,
        input_scales_are_reciprocal=True,
        input_scales_static=False,
        fast_math=None,
        activation="silu",
        quant_mode="nvfp4",
    )


def compare(active: torch.Tensor, capacity: torch.Tensor, *, active_rows: int) -> Metrics:
    lhs = active.float()
    rhs = capacity[:active_rows].float()
    diff = (lhs - rhs).abs()
    active_flat = lhs.reshape(-1)
    capacity_flat = rhs.reshape(-1)
    active_norm = float(torch.linalg.vector_norm(active_flat).item())
    capacity_norm = float(torch.linalg.vector_norm(capacity_flat).item())
    padded = capacity[active_rows:].float().reshape(-1)
    padded_norm = float(torch.linalg.vector_norm(padded).item()) if padded.numel() else 0.0
    if active_norm == 0.0 and capacity_norm == 0.0:
        cosine = 1.0 if float(diff.max().item()) == 0.0 else 0.0
    else:
        cosine = float(F.cosine_similarity(active_flat, capacity_flat, dim=0).item())
    return Metrics(
        max_abs=float(diff.max().item()),
        mean_abs=float(diff.mean().item()),
        rmse=float(diff.square().mean().sqrt().item()),
        cosine=cosine,
        active_norm=active_norm,
        capacity_norm=capacity_norm,
        padded_norm=padded_norm,
        finite=bool(
            torch.isfinite(active_flat).all().item()
            and torch.isfinite(capacity_flat).all().item()
        ),
    )


def summarize_routing_invariants(
    workspace_pool,
    capacity_output: torch.Tensor,
    *,
    active_rows: int,
    topk: int,
) -> RoutingInvariants:
    workspaces = list(getattr(workspace_pool, "workspaces", {}).values())
    workspace = workspaces[-1] if workspaces else None
    expected_routed_rows = active_rows * topk
    row_count_sum = None
    active_expert_count = None
    routed_rows_capacity = None
    implementation = None

    if workspace is not None:
        implementation = getattr(workspace, "implementation", None)
        row_counts = getattr(workspace, "row_counts", None)
        if row_counts is not None:
            row_count_sum = int(row_counts.sum().item())
        active_count = getattr(workspace, "active_expert_count", None)
        if active_count is not None:
            active_expert_count = int(active_count[0].item())
        routed_rows_capacity = getattr(workspace, "routed_rows_capacity", None)
        if routed_rows_capacity is not None:
            routed_rows_capacity = int(routed_rows_capacity)

    padded = capacity_output[active_rows:].float().reshape(-1)
    padded_output_norm = float(torch.linalg.vector_norm(padded).item()) if padded.numel() else 0.0
    row_count_matches = (
        None if row_count_sum is None else row_count_sum == expected_routed_rows
    )
    return RoutingInvariants(
        implementation=implementation,
        expected_routed_rows=expected_routed_rows,
        row_count_sum=row_count_sum,
        active_expert_count=active_expert_count,
        routed_rows_capacity=routed_rows_capacity,
        padded_output_norm=padded_output_norm,
        row_count_matches=row_count_matches,
        row_count_applicable=row_count_sum is not None,
        padded_output_zero=padded_output_norm <= 0.0,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=int, default=32)
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-tp", type=int, default=512)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--block-scale", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument(
        "--pad-input-mode",
        choices=("zero", "duplicate", "random"),
        default="zero",
    )
    parser.add_argument(
        "--pad-route-mode",
        choices=("zero", "duplicate", "random"),
        default="zero",
    )
    parser.add_argument(
        "--pad-weight-mode",
        choices=("zero", "duplicate", "random"),
        default="zero",
    )
    parser.add_argument(
        "--mask-padded-topk",
        action="store_true",
        help=(
            "Simulate SGLang TopK(num_token_non_padded=active): padded rows "
            "keep capacity-shaped tensors but get topk ids 0 and weights 0. "
            "This is the production graph-bucket contract before B12X MoE."
        ),
    )
    parser.add_argument("--force-dynamic", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--cosine-threshold", type=float, default=0.999)
    parser.add_argument("--max-abs-threshold", type=float, default=0.0)
    parser.add_argument(
        "--invariant-only",
        action="store_true",
        help=(
            "Pass on graph-padding invariants only: zero padded output and "
            "B12X routed-row counters equal active*topk. This is the right "
            "oracle for graph bucket padding; active-only/capacity launches "
            "are separate schedules and are not expected to be bit-identical."
        ),
    )
    parser.add_argument("--output", type=pathlib.Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.active <= 0 or args.capacity < args.active:
        raise SystemExit("--capacity must be >= --active > 0")
    device = require_sm120()
    torch.set_grad_enabled(False)
    clear_tp_moe_caches()
    case = make_case(args, device=device)
    active_output = torch.empty((args.active, args.hidden), dtype=torch.bfloat16, device=device)
    capacity_output = torch.empty((args.capacity, args.hidden), dtype=torch.bfloat16, device=device)
    active_workspace = allocate_tp_moe_workspace_pool()
    capacity_workspace = allocate_tp_moe_workspace_pool()
    env = {
        "B12X_DSV4_SILU_DIRECT": "0",
        "B12X_DSV4_DYNAMIC_MOE_BACKEND": "b12x",
    }
    if args.force_dynamic:
        env["B12X_STATIC_COMPACT_CUTOVER_PAIRS"] = "0"

    with env_overrides(env):
        for _ in range(args.warmup):
            launch(
                case,
                x_name="x_active",
                topk_name="topk_active",
                weights_name="weights_active",
                output=active_output,
                workspace=active_workspace,
            )
            launch(
                case,
                x_name="x_capacity",
                topk_name="topk_capacity",
                weights_name="weights_capacity",
                output=capacity_output,
                workspace=capacity_workspace,
            )
        torch.cuda.synchronize()
        counters_before = get_tp_moe_debug_counters()
        active_times: list[float] = []
        capacity_times: list[float] = []
        for _ in range(args.iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            launch(
                case,
                x_name="x_active",
                topk_name="topk_active",
                weights_name="weights_active",
                output=active_output,
                workspace=active_workspace,
            )
            end.record()
            end.synchronize()
            active_times.append(float(start.elapsed_time(end)) * 1000.0)

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            launch(
                case,
                x_name="x_capacity",
                topk_name="topk_capacity",
                weights_name="weights_capacity",
                output=capacity_output,
                workspace=capacity_workspace,
            )
            end.record()
            end.synchronize()
            capacity_times.append(float(start.elapsed_time(end)) * 1000.0)
        torch.cuda.synchronize()
        counters_after = get_tp_moe_debug_counters()

    metrics = compare(active_output, capacity_output, active_rows=args.active)
    routing_invariants = summarize_routing_invariants(
        capacity_workspace,
        capacity_output,
        active_rows=args.active,
        topk=args.topk,
    )
    counters = counter_delta(counters_before, counters_after)
    row_count_ok = routing_invariants.row_count_matches
    if (
        counters.get("micro_direct_launch_hits", 0) > 0
        and routing_invariants.implementation == "static"
        and routing_invariants.row_count_sum == 0
    ):
        routing_invariants = replace(
            routing_invariants,
            row_count_applicable=False,
        )
        row_count_ok = True
    exact_output_passed = (
        metrics.finite
        and metrics.cosine >= args.cosine_threshold
        and metrics.max_abs <= args.max_abs_threshold
    )
    invariant_passed = bool(
        metrics.finite
        and routing_invariants.padded_output_zero
        and row_count_ok
    )
    passed = invariant_passed if args.invariant_only else exact_output_passed
    result = Result(
        active=args.active,
        capacity=args.capacity,
        experts=args.experts,
        hidden=args.hidden,
        intermediate_tp=args.intermediate_tp,
        topk=args.topk,
        pad_input_mode=args.pad_input_mode,
        pad_route_mode=args.pad_route_mode,
        pad_weight_mode=args.pad_weight_mode,
        mask_padded_topk=bool(args.mask_padded_topk),
        force_dynamic=bool(args.force_dynamic),
        metrics=metrics,
        routing_invariants=routing_invariants,
        active_median_us=median_us(active_times),
        capacity_median_us=median_us(capacity_times),
        counters=counters,
        passed=passed,
    )

    print(
        "DSv4 MoE padded-capacity | "
        f"active={args.active} capacity={args.capacity} "
        f"pad=({args.pad_input_mode},{args.pad_route_mode},{args.pad_weight_mode}) "
        f"mask_padded_topk={args.mask_padded_topk} "
        f"force_dynamic={args.force_dynamic} "
        f"max_abs={metrics.max_abs:.8f} mean_abs={metrics.mean_abs:.8f} "
        f"cos={metrics.cosine:.10f} active_us={result.active_median_us:.1f} "
        f"capacity_us={result.capacity_median_us:.1f} "
        f"routed_rows={routing_invariants.row_count_sum}/"
        f"{routing_invariants.expected_routed_rows} "
        f"row_count_applicable={routing_invariants.row_count_applicable} "
        f"padded_norm={routing_invariants.padded_output_norm:.8f} "
        f"counters={result.counters} exact_pass={exact_output_passed} "
        f"invariant_pass={invariant_passed} pass={passed}"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(asdict(result), indent=2, sort_keys=True) + "\n"
        )
        print(f"wrote {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
