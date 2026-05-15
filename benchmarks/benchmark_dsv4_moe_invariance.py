#!/usr/bin/env python3
"""Check DSv4 TP4 MoE output invariance for duplicated routed rows.

This benchmark is intentionally different from benchmark_dsv4_moe.py:
it keeps the input row, top-k ids, and router weights identical across all
tokens, then compares outputs within one M bucket and across different M
buckets. That is the narrow contract exposed by identical-prompt DSv4 Flash
prefill waves.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import statistics
import sys
from dataclasses import asdict, dataclass
from typing import Iterator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from benchmarks.common import require_sm120
from b12x.cute.fp4 import swizzle_block_scale
from b12x.integration.tp_moe import (
    allocate_tp_moe_workspace_pool,
    b12x_moe_fp4,
    clear_tp_moe_caches,
    get_tp_moe_debug_counters,
)


@dataclass(frozen=True)
class Shape:
    tokens: int
    experts: int
    hidden: int
    intermediate_tp: int
    topk: int


@dataclass
class RunRow:
    variant: str
    shape: Shape
    within_max_abs: float
    within_mean_abs: float
    cross_max_abs: float | None
    cross_mean_abs: float | None
    median_us: float
    p90_us: float
    counters: dict[str, int]
    passed: bool
    error: str | None = None


@dataclass
class Case:
    x: torch.Tensor
    a1_gscale: torch.Tensor
    w1_fp4: torch.Tensor
    w1_blockscale: torch.Tensor
    w1_alphas: torch.Tensor
    a2_gscale: torch.Tensor
    w2_fp4: torch.Tensor
    w2_blockscale: torch.Tensor
    w2_alphas: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor


@contextlib.contextmanager
def env_overrides(overrides: dict[str, str]) -> Iterator[None]:
    old = {name: os.environ.get(name) for name in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def parse_env(values: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--env expects NAME=VALUE, got {value!r}")
        name, env_value = value.split("=", 1)
        if not name:
            raise ValueError(f"--env expects NAME=VALUE, got {value!r}")
        out[name] = env_value
    return out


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


def make_case(args: argparse.Namespace, *, device: torch.device) -> Case:
    max_m = max(args.batch_sizes)
    torch.manual_seed(args.seed)
    row = (
        torch.randn(1, args.hidden, dtype=torch.float32, device=device)
        * float(args.activation_scale)
    ).to(torch.bfloat16)
    x = row.expand(max_m, args.hidden).contiguous()

    topk_row = torch.arange(args.topk, dtype=torch.int32, device=device).view(1, args.topk)
    topk_ids = topk_row.expand(max_m, args.topk).contiguous()
    if args.router_weight_mode == "uniform":
        topk_weights = torch.full(
            (max_m, args.topk),
            1.0 / float(args.topk),
            dtype=torch.float32,
            device=device,
        )
    else:
        logits = torch.randn(1, args.topk, dtype=torch.float32, device=device)
        topk_weights = torch.softmax(logits, dim=-1).expand(max_m, args.topk).contiguous()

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
    scale_shape = (1,) if args.scalar_scales else (args.experts,)
    return Case(
        x=x,
        a1_gscale=torch.full(scale_shape, 1.0, dtype=torch.float32, device=device),
        w1_fp4=w1_fp4,
        w1_blockscale=make_scale_storage(
            args.experts,
            2 * args.intermediate_tp,
            args.hidden,
            device=device,
            value=args.block_scale,
        ),
        w1_alphas=torch.full((args.experts,), args.alpha, dtype=torch.float32, device=device),
        a2_gscale=torch.full(scale_shape, 1.0, dtype=torch.float32, device=device),
        w2_fp4=w2_fp4,
        w2_blockscale=make_scale_storage(
            args.experts,
            args.hidden,
            args.intermediate_tp,
            device=device,
            value=args.block_scale,
        ),
        w2_alphas=torch.full((args.experts,), args.alpha, dtype=torch.float32, device=device),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )


def counter_delta(before: dict[str, object], after: dict[str, object]) -> dict[str, int]:
    delta: dict[str, int] = {}
    for key, value in after.items():
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        old = before.get(key, 0)
        if isinstance(old, int) and not isinstance(old, bool):
            delta[key] = int(value) - int(old)
    return delta


def summarize_us(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    p90_idx = min(len(ordered) - 1, max(0, int(0.9 * len(ordered)) - 1))
    return statistics.median(ordered), ordered[p90_idx]


def launch_once(
    case: Case,
    *,
    tokens: int,
    output: torch.Tensor,
    workspace,
    fast_math: bool | None,
) -> torch.Tensor:
    output.fill_(float("nan"))
    return b12x_moe_fp4(
        case.x[:tokens],
        case.a1_gscale,
        case.w1_fp4,
        case.w1_blockscale,
        case.w1_alphas,
        case.a2_gscale,
        case.w2_fp4,
        case.w2_blockscale,
        case.w2_alphas,
        case.topk_weights[:tokens],
        case.topk_ids[:tokens],
        workspace=workspace,
        output=output,
        input_scales_are_reciprocal=True,
        input_scales_static=False,
        fast_math=fast_math,
        activation="silu",
        quant_mode="nvfp4",
    )


def run_variant_shape(
    case: Case,
    *,
    args: argparse.Namespace,
    device: torch.device,
    variant: str,
    tokens: int,
    env: dict[str, str],
) -> tuple[torch.Tensor, RunRow]:
    clear_tp_moe_caches()
    output = torch.empty((tokens, args.hidden), dtype=torch.bfloat16, device=device)
    workspace = allocate_tp_moe_workspace_pool()
    fast_math = None if args.fast_math is None else args.fast_math
    with env_overrides(env):
        for _ in range(args.warmup):
            launch_once(case, tokens=tokens, output=output, workspace=workspace, fast_math=fast_math)
        torch.cuda.synchronize()
        before = get_tp_moe_debug_counters()
        timings: list[float] = []
        for _ in range(args.iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            launch_once(case, tokens=tokens, output=output, workspace=workspace, fast_math=fast_math)
            end.record()
            end.synchronize()
            timings.append(float(start.elapsed_time(end)) * 1000.0)
        torch.cuda.synchronize()
        after = get_tp_moe_debug_counters()

    out = output.detach().clone()
    diff = (out.float() - out[:1].float()).abs()
    within_max = float(diff.max().item())
    within_mean = float(diff.mean().item())
    median_us, p90_us = summarize_us(timings)
    row = RunRow(
        variant=variant,
        shape=Shape(
            tokens=tokens,
            experts=args.experts,
            hidden=args.hidden,
            intermediate_tp=args.intermediate_tp,
            topk=args.topk,
        ),
        within_max_abs=within_max,
        within_mean_abs=within_mean,
        cross_max_abs=None,
        cross_mean_abs=None,
        median_us=median_us,
        p90_us=p90_us,
        counters=counter_delta(before, after),
        passed=within_max <= args.max_abs_threshold,
    )
    return out, row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 12, 13, 16])
    parser.add_argument("--variants", nargs="+", choices=("generic", "direct"), default=["generic", "direct"])
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-tp", type=int, default=512)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--block-scale", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--router-weight-mode", choices=("uniform", "softmax"), default="uniform")
    parser.add_argument("--scalar-scales", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument(
        "--direct-max-m",
        type=int,
        default=None,
        help="Optional B12X_MOE_DIRECT_MAX_M cap. Omit to test the code default.",
    )
    parser.add_argument("--max-abs-threshold", type=float, default=0.0)
    parser.add_argument("--fast-math", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--env", action="append", default=[], help="Extra NAME=VALUE override for all variants")
    parser.add_argument("--output", type=pathlib.Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if min(args.batch_sizes) <= 0:
        raise SystemExit("--batch-sizes must be positive")
    device = require_sm120()
    torch.set_grad_enabled(False)
    case = make_case(args, device=device)
    base_env = parse_env(args.env)
    rows: list[RunRow] = []
    outputs: dict[tuple[str, int], torch.Tensor] = {}
    baselines: dict[str, torch.Tensor] = {}

    print(
        "DSv4 MoE duplicate-row invariance | "
        f"M={args.batch_sizes} E={args.experts} K={args.hidden} "
        f"N_tp={args.intermediate_tp} topk={args.topk}"
    )
    for variant in args.variants:
        variant_env = dict(base_env)
        variant_env["B12X_DSV4_SILU_DIRECT"] = "1" if variant == "direct" else "0"
        if variant == "direct" and args.direct_max_m is not None:
            variant_env["B12X_MOE_DIRECT_MAX_M"] = str(args.direct_max_m)
        baseline = None
        for tokens in args.batch_sizes:
            try:
                out, row = run_variant_shape(
                    case,
                    args=args,
                    device=device,
                    variant=variant,
                    tokens=tokens,
                    env=variant_env,
                )
                if baseline is None:
                    baseline = out[0].detach().clone()
                    baselines[variant] = baseline
                cross = (out[0].float() - baseline.float()).abs()
                row.cross_max_abs = float(cross.max().item())
                row.cross_mean_abs = float(cross.mean().item())
                row.passed = (
                    row.within_max_abs <= args.max_abs_threshold
                    and row.cross_max_abs <= args.max_abs_threshold
                )
                outputs[(variant, tokens)] = out
            except Exception as exc:
                row = RunRow(
                    variant=variant,
                    shape=Shape(tokens, args.experts, args.hidden, args.intermediate_tp, args.topk),
                    within_max_abs=float("nan"),
                    within_mean_abs=float("nan"),
                    cross_max_abs=float("nan"),
                    cross_mean_abs=float("nan"),
                    median_us=float("nan"),
                    p90_us=float("nan"),
                    counters={},
                    passed=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            rows.append(row)
            print(
                f"{variant:7s} M={tokens:>2} "
                f"within_max={row.within_max_abs:.8f} "
                f"cross_max={row.cross_max_abs:.8f} "
                f"median={row.median_us:.1f}us "
                f"counters={row.counters} "
                f"pass={row.passed}"
                + (f" error={row.error}" if row.error else "")
            )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "benchmark": "dsv4_moe_duplicate_row_invariance",
            "args": {key: str(value) if isinstance(value, pathlib.Path) else value for key, value in vars(args).items()},
            "env": {name: os.environ.get(name) for name in sorted(base_env)},
            "rows": [
                {
                    **asdict(row),
                    "shape": asdict(row.shape),
                }
                for row in rows
            ],
        }
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.output}")

    return 0 if all(row.passed for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
