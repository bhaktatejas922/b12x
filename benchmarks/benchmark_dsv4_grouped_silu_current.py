#!/usr/bin/env python3
"""Benchmark the DSv4 current-shape expert-grouped SiLU stepping-stone.

This is a focused harness, not serving integration.  It compares the isolated
expert-grouped schedule from ``b12x.moe.fused.dsv4_grouped_silu_current``
against the current ``b12x_moe_fp4`` path for:

    M in {16, 32}, topk=6, K=4096, N_tp=512, E=256

The candidate is correctness-first Torch code.  Its purpose is to preserve and
measure the M2 expert-grouped W13/W2 reuse contract on the current DSv4 surface
before any production CuTe port is attempted.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _name in list(sys.modules):
    if _name == "b12x" or _name.startswith("b12x."):
        del sys.modules[_name]

from benchmarks.common import make_l2_flush_fn, require_sm120
from b12x.cute.fp4 import swizzle_block_scale
from b12x.integration.tp_moe import allocate_tp_moe_workspace_pool, b12x_moe_fp4, clear_tp_moe_caches
from b12x.moe.fused.dsv4_grouped_silu_current import (
    DSV4_CURRENT_EXPERTS,
    DSV4_CURRENT_K,
    DSV4_CURRENT_N_TP,
    DSV4_CURRENT_TOPK,
    compare_outputs,
    grouped_activation_fc2_scatter_current_reference,
    grouped_fc1_current_reference,
    make_grouped_route_plan,
)


@dataclass(frozen=True)
class Timing:
    median_event_ms: float
    p90_event_ms: float
    median_wall_ms: float
    p90_wall_ms: float
    min_event_ms: float
    max_event_ms: float


@dataclass(frozen=True)
class Correctness:
    max_abs: float
    mean_abs: float
    rmse: float
    cosine: float
    finite: bool
    passed: bool


@dataclass(frozen=True)
class ShapeResult:
    tokens: int
    routed_rows: int
    active_routed_experts: int
    max_rows_per_expert: int
    baseline: Timing
    grouped_pack: Timing
    grouped_fc1: Timing
    grouped_activation_fc2_scatter: Timing
    grouped_total_event_ms: float
    grouped_total_wall_ms: float
    grouped_speedup_event_vs_baseline: float
    grouped_speedup_wall_vs_baseline: float
    correctness: Correctness
    promotion_candidate: bool


def _p90(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(0.9 * len(ordered)) - 1))]


def summarize(event_ms: list[float], wall_ms: list[float]) -> Timing:
    return Timing(
        median_event_ms=float(statistics.median(event_ms)),
        p90_event_ms=float(_p90(event_ms)),
        median_wall_ms=float(statistics.median(wall_ms)),
        p90_wall_ms=float(_p90(wall_ms)),
        min_event_ms=float(min(event_ms)),
        max_event_ms=float(max(event_ms)),
    )


def time_cuda(
    fn: Callable[[], object],
    *,
    warmup: int,
    iters: int,
    l2_flush: Callable[[], None] | None,
) -> tuple[Timing, object]:
    last = None
    for _ in range(warmup):
        if l2_flush is not None:
            l2_flush()
        last = fn()
    torch.cuda.synchronize()

    event_ms: list[float] = []
    wall_ms: list[float] = []
    for _ in range(iters):
        if l2_flush is not None:
            l2_flush()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start.record()
        last = fn()
        end.record()
        end.synchronize()
        wall_ms.append((time.perf_counter() - wall_start) * 1000.0)
        event_ms.append(start.elapsed_time(end))
    return summarize(event_ms, wall_ms), last


def _make_scale_storage(
    experts: int,
    rows: int,
    cols: int,
    *,
    value: float,
    device: torch.device,
) -> torch.Tensor:
    scale = torch.full(
        (experts, rows, cols // 16),
        value,
        dtype=torch.float32,
        device=device,
    ).to(torch.float8_e4m3fn)
    return swizzle_block_scale(scale)


def make_case(args: argparse.Namespace, *, tokens: int, device: torch.device):
    torch.manual_seed(int(args.seed) + tokens)
    x = (
        torch.randn(tokens, DSV4_CURRENT_K, dtype=torch.float32, device=device)
        * float(args.activation_scale)
    ).to(torch.bfloat16)
    logits = torch.randn(tokens, DSV4_CURRENT_EXPERTS, dtype=torch.float32, device=device)
    topk_logits, topk_ids = torch.topk(logits, k=DSV4_CURRENT_TOPK, dim=-1)
    topk_weights = torch.softmax(topk_logits, dim=-1).contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()

    w1_fp4 = torch.randint(
        0,
        256,
        (DSV4_CURRENT_EXPERTS, 2 * DSV4_CURRENT_N_TP, DSV4_CURRENT_K // 2),
        dtype=torch.uint8,
        device=device,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (DSV4_CURRENT_EXPERTS, DSV4_CURRENT_K, DSV4_CURRENT_N_TP // 2),
        dtype=torch.uint8,
        device=device,
    )
    w1_blockscale = _make_scale_storage(
        DSV4_CURRENT_EXPERTS,
        2 * DSV4_CURRENT_N_TP,
        DSV4_CURRENT_K,
        value=float(args.block_scale),
        device=device,
    )
    w2_blockscale = _make_scale_storage(
        DSV4_CURRENT_EXPERTS,
        DSV4_CURRENT_K,
        DSV4_CURRENT_N_TP,
        value=float(args.block_scale),
        device=device,
    )
    w1_alphas = torch.full((DSV4_CURRENT_EXPERTS,), float(args.alpha), dtype=torch.float32, device=device)
    w2_alphas = torch.full((DSV4_CURRENT_EXPERTS,), float(args.alpha), dtype=torch.float32, device=device)
    a1_gscale = torch.ones((), dtype=torch.float32, device=device)
    a2_gscale = torch.ones((), dtype=torch.float32, device=device)
    return (
        x,
        a1_gscale,
        w1_fp4,
        w1_blockscale,
        w1_alphas,
        a2_gscale,
        w2_fp4,
        w2_blockscale,
        w2_alphas,
        topk_weights,
        topk_ids,
    )


def run_baseline(case, output: torch.Tensor) -> torch.Tensor:
    workspace = allocate_tp_moe_workspace_pool()
    return b12x_moe_fp4(
        *case,
        workspace=workspace,
        output=output,
        input_scales_are_reciprocal=True,
        input_scales_static=True,
        fast_math=False,
        activation="silu",
    )


def run_shape(
    args: argparse.Namespace,
    *,
    tokens: int,
    device: torch.device,
    l2_flush: Callable[[], None] | None,
) -> ShapeResult:
    clear_tp_moe_caches()
    case = make_case(args, tokens=tokens, device=device)
    output_baseline = torch.empty_like(case[0])
    output_grouped = torch.empty_like(case[0])

    def baseline_fn():
        return run_baseline(case, output_baseline)

    baseline_timing, _ = time_cuda(
        baseline_fn,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )
    baseline_ref = output_baseline.detach().clone()

    plan_box = {}

    def pack_fn():
        plan = make_grouped_route_plan(case[-1], case[-2])
        plan_box["plan"] = plan
        return plan

    pack_timing, plan = time_cuda(pack_fn, warmup=args.warmup, iters=args.iters, l2_flush=l2_flush)
    assert plan is not None

    fc1_box = {}

    def fc1_fn():
        fc1 = grouped_fc1_current_reference(
            a=case[0],
            a1_gscale=case[1],
            w1_fp4=case[2],
            w1_blockscale=case[3],
            w1_alphas=case[4],
            plan=plan,
        )
        fc1_box["fc1"] = fc1
        return fc1

    fc1_timing, fc1 = time_cuda(fc1_fn, warmup=args.warmup, iters=args.iters, l2_flush=l2_flush)
    assert fc1 is not None

    def act_fc2_fn():
        return grouped_activation_fc2_scatter_current_reference(
            fc1=fc1,
            a2_gscale=case[5],
            w2_fp4=case[6],
            w2_blockscale=case[7],
            w2_alphas=case[8],
            plan=plan,
            tokens=tokens,
            output=output_grouped,
        )

    act_fc2_timing, _ = time_cuda(
        act_fc2_fn,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )
    metrics = compare_outputs(baseline_ref, output_grouped)
    correctness = Correctness(
        max_abs=metrics.max_abs,
        mean_abs=metrics.mean_abs,
        rmse=metrics.rmse,
        cosine=metrics.cosine,
        finite=metrics.finite,
        passed=bool(
            metrics.finite
            and metrics.cosine >= args.cosine_threshold
            and metrics.max_abs <= args.max_abs_threshold
        ),
    )

    grouped_total_event_ms = (
        pack_timing.median_event_ms
        + fc1_timing.median_event_ms
        + act_fc2_timing.median_event_ms
    )
    grouped_total_wall_ms = (
        pack_timing.median_wall_ms
        + fc1_timing.median_wall_ms
        + act_fc2_timing.median_wall_ms
    )
    baseline_event = max(baseline_timing.median_event_ms, 1e-9)
    baseline_wall = max(baseline_timing.median_wall_ms, 1e-9)
    active_routed = int((plan.row_counts > 0).sum().item())
    max_rows_per_expert = int(plan.row_counts.max().item())
    speedup_event = baseline_event / max(grouped_total_event_ms, 1e-9)
    speedup_wall = baseline_wall / max(grouped_total_wall_ms, 1e-9)
    promotion_candidate = bool(
        correctness.passed
        and speedup_event >= float(args.promotion_speedup)
        and speedup_wall >= float(args.promotion_speedup)
    )
    return ShapeResult(
        tokens=tokens,
        routed_rows=tokens * DSV4_CURRENT_TOPK,
        active_routed_experts=active_routed,
        max_rows_per_expert=max_rows_per_expert,
        baseline=baseline_timing,
        grouped_pack=pack_timing,
        grouped_fc1=fc1_timing,
        grouped_activation_fc2_scatter=act_fc2_timing,
        grouped_total_event_ms=grouped_total_event_ms,
        grouped_total_wall_ms=grouped_total_wall_ms,
        grouped_speedup_event_vs_baseline=speedup_event,
        grouped_speedup_wall_vs_baseline=speedup_wall,
        correctness=correctness,
        promotion_candidate=promotion_candidate,
    )


def default_output_path() -> pathlib.Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return ROOT / "benchmarks" / "results" / f"dsv4_grouped_silu_current_{stamp}.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--seed", type=int, default=20260511)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--block-scale", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--cosine-threshold", type=float, default=0.995)
    parser.add_argument("--max-abs-threshold", type=float, default=1024.0)
    parser.add_argument("--promotion-speedup", type=float, default=1.12)
    parser.add_argument("--flush-l2", action="store_true", default=False)
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    return parser.parse_args()


def print_row(row: ShapeResult) -> None:
    print(
        f"M={row.tokens:>2} "
        f"baseline={row.baseline.median_event_ms:8.3f}ms "
        f"grouped_total={row.grouped_total_event_ms:8.3f}ms "
        f"speedup={row.grouped_speedup_event_vs_baseline:6.3f}x "
        f"pack={row.grouped_pack.median_event_ms:8.3f}ms "
        f"fc1={row.grouped_fc1.median_event_ms:8.3f}ms "
        f"act_fc2={row.grouped_activation_fc2_scatter.median_event_ms:8.3f}ms "
        f"cos={row.correctness.cosine:.6f} "
        f"max_abs={row.correctness.max_abs:.4f} "
        f"activeE={row.active_routed_experts} "
        f"promote={row.promotion_candidate}"
    )


def main() -> int:
    args = parse_args()
    device = require_sm120()
    torch.set_grad_enabled(False)
    l2_flush = make_l2_flush_fn(args.flush_l2, args.l2_flush_bytes)

    rows: list[ShapeResult] = []
    for tokens in args.batch_sizes:
        if tokens not in (16, 32):
            raise SystemExit("this harness is intentionally limited to M=16 and M=32")
        row = run_shape(args, tokens=tokens, device=device, l2_flush=l2_flush)
        rows.append(row)
        print_row(row)

    output = args.output or default_output_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized_args = {
        key: str(value) if isinstance(value, pathlib.Path) else value
        for key, value in vars(args).items()
    }
    payload = {
        "benchmark": "dsv4_grouped_silu_current",
        "surface": {
            "tokens": list(args.batch_sizes),
            "topk": DSV4_CURRENT_TOPK,
            "hidden": DSV4_CURRENT_K,
            "intermediate_tp": DSV4_CURRENT_N_TP,
            "experts": DSV4_CURRENT_EXPERTS,
        },
        "notes": (
            "Candidate is a Torch reference preserving expert-grouped W13/W2 reuse; "
            "it is not production dispatch and is not eligible for promotion unless "
            "both correctness and the configured speedup threshold pass."
        ),
        "args": serialized_args,
        "rows": [asdict(row) for row in rows],
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output}")
    return 0 if all(row.correctness.passed for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
