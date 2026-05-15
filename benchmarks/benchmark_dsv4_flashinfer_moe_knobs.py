#!/usr/bin/env python3
"""Gate FlashInfer CUTLASS MoE runtime knobs on DSv4 TP4 shapes.

This benchmark is intentionally narrow. It measures only API-level knobs that
the B12X DSv4 dynamic MoE bridge could pass through without changing tensor
layouts:

- current bridge equivalent: ``tune_max_num_tokens=max(16, M)``
- PDL explicitly disabled
- power-of-two tuning bucket
- FlashInfer min-latency mode

The gate is same-process CUDA graph replay on exact DSv4 NVFP4 MoE shapes.
It is not a substitute for a full serving run; it only decides whether a knob
has enough local headroom to justify one.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import json
import pathlib
from typing import Any

import torch

from benchmarks.benchmark_dsv4_moe import (
    DSv4MoEShape,
    _routing_stats,
    check_outputs,
    make_case,
    summarize_us,
)
from benchmarks.common import bench_cuda_graph, capture_cuda_graph, require_sm120


def _parse_int_list(raw: str) -> list[int]:
    values = [int(part.strip()) for part in raw.replace(";", ",").split(",") if part.strip()]
    if not values:
        raise ValueError("expected at least one integer")
    return values


def _parse_patterns(raw: str) -> list[tuple[str, int]]:
    patterns: list[tuple[str, int]] = []
    for item in raw.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            name, active = item.split(":", 1)
            patterns.append((name.strip(), int(active)))
        else:
            patterns.append((item, 64))
    if not patterns:
        raise ValueError("expected at least one routing pattern")
    return patterns


def _next_power_of_2(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _variant_specs(*, include_autotune: bool) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = [
        {
            "name": "default_exact_pdl_auto",
            "min_latency_mode": False,
            "enable_pdl": None,
            "tune_mode": "exact",
            "autotune": False,
            "bucket_policy": "current",
        },
        {
            "name": "default_exact_pdl_false",
            "min_latency_mode": False,
            "enable_pdl": False,
            "tune_mode": "exact",
            "autotune": False,
            "bucket_policy": "current",
        },
        {
            "name": "default_pow2_pdl_auto",
            "min_latency_mode": False,
            "enable_pdl": None,
            "tune_mode": "pow2",
            "autotune": False,
            "bucket_policy": "current",
        },
        {
            "name": "minlat_exact_pdl_auto",
            "min_latency_mode": True,
            "enable_pdl": None,
            "tune_mode": "exact",
            "autotune": False,
            "bucket_policy": "current",
        },
        {
            "name": "minlat_exact_pdl_false",
            "min_latency_mode": True,
            "enable_pdl": False,
            "tune_mode": "exact",
            "autotune": False,
            "bucket_policy": "current",
        },
    ]
    if include_autotune:
        variants.extend(
            [
                {
                    "name": "autotune_current_exact_pdl_auto",
                    "min_latency_mode": False,
                    "enable_pdl": None,
                    "tune_mode": "exact",
                    "autotune": True,
                    "bucket_policy": "current",
                },
                {
                    "name": "autotune_hybrid_exact_pdl_auto",
                    "min_latency_mode": False,
                    "enable_pdl": None,
                    "tune_mode": "exact",
                    "autotune": True,
                    "bucket_policy": "hybrid",
                },
            ]
        )
    return variants


def _tune_max_num_tokens(tokens: int, mode: str) -> int:
    if mode == "exact":
        return max(16, int(tokens))
    if mode == "pow2":
        return max(16, _next_power_of_2(int(tokens)))
    raise ValueError(f"unknown tune mode: {mode}")


def _next_positive_power_of_2(value: int) -> int:
    if value < 1:
        return 1
    return 1 << (value - 1).bit_length()


def _ceil_to_step(value: int, step: int) -> int:
    return ((value + step - 1) // step) * step


def _get_hybrid_num_tokens_buckets(
    max_num_tokens: int, min_num_tokens: int = 1
) -> tuple[int, ...]:
    # Mirrors upstream FlashInfer's post-0.6.8 hybrid MoE tuning buckets.
    phase1_end = 256
    phase2_step = 256
    phase2_end = 2048
    phase3_step = 512
    phase3_end = 4096
    buckets: list[int] = []

    m = max(min_num_tokens, 1)
    while m <= min(max_num_tokens, phase1_end):
        buckets.append(m)
        m *= 2

    m = phase1_end + phase2_step
    while m <= min(max_num_tokens, phase2_end):
        buckets.append(m)
        m += phase2_step

    m = phase2_end + phase3_step
    while m <= min(max_num_tokens, phase3_end):
        buckets.append(m)
        m += phase3_step

    m = phase3_end * 2
    while m <= max_num_tokens:
        buckets.append(m)
        m *= 2

    if not buckets or buckets[-1] != max_num_tokens:
        buckets.append(max_num_tokens)
    return tuple(sorted(set(buckets)))


def _map_to_hybrid_bucket_uncapped(value: int) -> int:
    if value <= 0:
        return 1
    if value <= 256:
        return _next_positive_power_of_2(value)
    if value <= 2048:
        return _ceil_to_step(value, 256)
    if value <= 4096:
        return _ceil_to_step(value, 512)
    return _next_positive_power_of_2(value)


@contextlib.contextmanager
def _flashinfer_bucket_policy(policy: str):
    if policy == "current":
        yield
        return
    if policy != "hybrid":
        raise ValueError(f"unknown FlashInfer bucket policy: {policy}")

    import flashinfer.fused_moe.core as core

    old_get = core.get_last_power_of_2_num_tokens_buckets
    old_map = core.last_positive_power_of_2
    core.get_last_power_of_2_num_tokens_buckets = _get_hybrid_num_tokens_buckets
    core.last_positive_power_of_2 = _map_to_hybrid_bucket_uncapped
    try:
        yield
    finally:
        core.get_last_power_of_2_num_tokens_buckets = old_get
        core.last_positive_power_of_2 = old_map


def _reset_flashinfer_autotuner() -> None:
    from flashinfer.autotuner import AutoTuner

    tuner = AutoTuner.get()
    with tuner._lock:
        tuner.profiling_cache.clear()
        tuner._file_configs.clear()
        tuner._logged_file_hits.clear()
        tuner._dirty = False
    AutoTuner._find_nearest_profile.cache_clear()


def _make_flashinfer_launch(case, *, output: torch.Tensor, variant: dict[str, Any]):
    from flashinfer.fused_moe import cutlass_fused_moe

    topk_ids = case.topk_ids.to(torch.int32).contiguous()
    topk_weights = case.topk_weights.contiguous()
    quant_scales = [
        case.a1_gscale,
        case.w1_blockscale.view(torch.int32),
        case.w1_alphas,
        case.a2_gscale,
        case.w2_blockscale.view(torch.int32),
        case.w2_alphas,
    ]
    tune_max_num_tokens = _tune_max_num_tokens(
        int(case.x.shape[0]), str(variant["tune_mode"])
    )

    def launch() -> torch.Tensor:
        result = cutlass_fused_moe(
            output=output,
            input=case.x,
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights,
            fc1_expert_weights=case.w1_fp4.view(torch.long),
            fc2_expert_weights=case.w2_fp4.view(torch.long),
            output_dtype=torch.bfloat16,
            quant_scales=quant_scales,
            input_sf=None,
            tp_size=4,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            tune_max_num_tokens=tune_max_num_tokens,
            min_latency_mode=bool(variant["min_latency_mode"]),
            enable_pdl=variant["enable_pdl"],
        )
        if isinstance(result, (list, tuple)):
            return result[0]
        return result

    return launch, tune_max_num_tokens


def benchmark_one(shape: DSv4MoEShape, *, args: argparse.Namespace, device: torch.device):
    case = make_case(shape, args=args, device=device)
    route_stats = _routing_stats(case.topk_ids, shape.experts)
    variants = _variant_specs(include_autotune=bool(args.include_autotune))
    outputs: dict[str, torch.Tensor] = {}
    launches = {}
    tune_tokens: dict[str, int] = {}

    for variant in variants:
        output = torch.empty_like(case.x)
        launch, tune_max_num_tokens = _make_flashinfer_launch(
            case, output=output, variant=variant
        )
        outputs[str(variant["name"])] = output
        launches[str(variant["name"])] = launch
        tune_tokens[str(variant["name"])] = tune_max_num_tokens

    ref_name = "default_exact_pdl_auto"
    launches[ref_name]()
    torch.cuda.synchronize()
    reference = outputs[ref_name].clone()

    rows: list[dict[str, Any]] = []
    for variant in variants:
        name = str(variant["name"])
        try:
            _reset_flashinfer_autotuner()
            with _flashinfer_bucket_policy(str(variant["bucket_policy"])):
                if bool(variant["autotune"]):
                    from flashinfer.autotuner import autotune

                    with autotune(True):
                        launches[name]()
                        torch.cuda.synchronize()
                launches[name]()
                torch.cuda.synchronize()
                correctness = check_outputs(
                    reference,
                    outputs[name],
                    cosine_threshold=float(args.cosine_threshold),
                    max_abs_threshold=float(args.max_abs_threshold),
                )
                graph = capture_cuda_graph(launches[name], warmup=int(args.warmup))
                stats = bench_cuda_graph(graph, replays=int(args.iters), l2_flush=None)
            timing = summarize_us(stats["replay_us"])
            row = {
                "shape": asdict(shape),
                "routing_pattern": args.routing_pattern,
                "active_experts": route_stats.active_experts,
                "max_routes_per_expert": route_stats.max_routes_per_expert,
                "mean_routes_per_active_expert": route_stats.mean_routes_per_active_expert,
                "variant": name,
                "min_latency_mode": bool(variant["min_latency_mode"]),
                "enable_pdl": variant["enable_pdl"],
                "autotune": bool(variant["autotune"]),
                "bucket_policy": str(variant["bucket_policy"]),
                "tune_max_num_tokens": tune_tokens[name],
                "timing": asdict(timing),
                "correctness": asdict(correctness),
                "passed": bool(correctness.passed),
                "error": None,
            }
        except Exception as exc:
            row = {
                "shape": asdict(shape),
                "routing_pattern": args.routing_pattern,
                "active_experts": route_stats.active_experts,
                "max_routes_per_expert": route_stats.max_routes_per_expert,
                "mean_routes_per_active_expert": route_stats.mean_routes_per_active_expert,
                "variant": name,
                "min_latency_mode": bool(variant["min_latency_mode"]),
                "enable_pdl": variant["enable_pdl"],
                "autotune": bool(variant["autotune"]),
                "bucket_policy": str(variant["bucket_policy"]),
                "tune_max_num_tokens": tune_tokens[name],
                "timing": None,
                "correctness": None,
                "passed": False,
                "error": repr(exc),
            }
        rows.append(row)

    baseline = next(row for row in rows if row["variant"] == ref_name)
    if baseline["timing"] is not None:
        baseline_us = float(baseline["timing"]["median_us"])
        for row in rows:
            if row["timing"] is not None:
                row["speedup_vs_default"] = baseline_us / float(row["timing"]["median_us"])
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", default="40,64,96,128")
    parser.add_argument(
        "--routing-patterns",
        default="active_pool:64,hash_like:64",
        help="Comma list of pattern[:active_experts] entries.",
    )
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-tp", type=int, default=512)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--routing-tile-tokens", type=int, default=4)
    parser.add_argument("--routing-hash-stride", type=int, default=131)
    parser.add_argument("--routing-hash-delta", type=int, default=17)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--block-scale", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=160)
    parser.add_argument("--cosine-threshold", type=float, default=0.999)
    parser.add_argument("--max-abs-threshold", type=float, default=1024.0)
    parser.add_argument(
        "--include-autotune",
        action="store_true",
        help="Also profile FlashInfer tactics and test upstream-style hybrid token buckets.",
    )
    parser.add_argument("--output-json", type=pathlib.Path)
    parser.add_argument("--output-tsv", type=pathlib.Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_grad_enabled(False)
    device = require_sm120()
    all_rows: list[dict[str, Any]] = []

    for pattern, active_experts in _parse_patterns(args.routing_patterns):
        args.routing_pattern = pattern
        args.routing_active_experts = active_experts
        for tokens in _parse_int_list(args.batch_sizes):
            shape = DSv4MoEShape(
                tokens=tokens,
                experts=int(args.experts),
                hidden=int(args.hidden),
                intermediate_tp=int(args.intermediate_tp),
                topk=int(args.topk),
            )
            rows = benchmark_one(shape, args=args, device=device)
            all_rows.extend(rows)
            for row in rows:
                timing = row["timing"] or {}
                correctness = row["correctness"] or {}
                print(
                    f"{pattern:>11} M={tokens:>3} {row['variant']:<28} "
                    f"median={timing.get('median_us', float('nan')):8.2f}us "
                    f"speedup={row.get('speedup_vs_default', float('nan')):6.3f} "
                    f"cos={correctness.get('cosine', float('nan')):.6f} "
                    f"pass={row['passed']} err={row['error']}",
                    flush=True,
                )

    payload = {
        "benchmark": "dsv4_flashinfer_moe_knobs",
        "device": torch.cuda.get_device_name(torch.cuda.current_device()),
        "args": {
            key: str(value) if isinstance(value, pathlib.Path) else value
            for key, value in vars(args).items()
        },
        "rows": all_rows,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if args.output_tsv is not None:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w", encoding="utf-8") as handle:
            handle.write(
                "routing_pattern\ttokens\tvariant\tactive_experts\tmax_routes_per_expert\t"
                "autotune\tbucket_policy\ttune_max_num_tokens\tmedian_us\tp90_us\tspeedup_vs_default\t"
                "cosine\tmax_abs\tpassed\terror\n"
            )
            for row in all_rows:
                timing = row["timing"] or {}
                correctness = row["correctness"] or {}
                shape = row["shape"]
                handle.write(
                    f"{row['routing_pattern']}\t{shape['tokens']}\t{row['variant']}\t"
                    f"{row['active_experts']}\t{row['max_routes_per_expert']}\t"
                    f"{int(bool(row['autotune']))}\t{row['bucket_policy']}\t"
                    f"{row['tune_max_num_tokens']}\t{timing.get('median_us', '')}\t"
                    f"{timing.get('p90_us', '')}\t{row.get('speedup_vs_default', '')}\t"
                    f"{correctness.get('cosine', '')}\t{correctness.get('max_abs', '')}\t"
                    f"{int(bool(row['passed']))}\t{row['error']}\n"
                )

    any_valid = any(row["timing"] is not None for row in all_rows)
    return 0 if any_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
