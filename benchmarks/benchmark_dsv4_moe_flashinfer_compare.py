#!/usr/bin/env python3
"""Compare B12X DSv4 TP4 MoE against FlashInfer CUTLASS on exact small-M shapes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import pathlib
import sys
from typing import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from benchmarks.benchmark_dsv4_moe import (  # noqa: E402
    DSv4MoEShape,
    candidate_changes_backend_plan,
    check_outputs,
    make_case,
    make_launch,
    summarize_us,
    _routing_stats,
)
from benchmarks.common import bench_cuda_graph, capture_cuda_graph, make_l2_flush_fn, require_sm120  # noqa: E402
from b12x.integration.tp_moe import clear_tp_moe_caches  # noqa: E402


def _parse_int_list(raw: str) -> list[int]:
    values: list[int] = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    if not values:
        raise ValueError("expected at least one integer")
    return values


def make_flashinfer_launch(
    case,
    *,
    output: torch.Tensor,
    tp_size: int,
    tp_rank: int,
) -> Callable[[], torch.Tensor]:
    from flashinfer.fused_moe import cutlass_fused_moe as flashinfer_cutlass_fused_moe

    quant_scales = [
        case.a1_gscale,
        case.w1_blockscale.view(torch.int32),
        case.w1_alphas,
        case.a2_gscale,
        case.w2_blockscale.view(torch.int32),
        case.w2_alphas,
    ]
    tune_max_num_tokens = max(16, int(case.x.shape[0]))

    def launch() -> torch.Tensor:
        flashinfer_cutlass_fused_moe(
            output=output,
            input=case.x,
            token_selected_experts=case.topk_ids.to(torch.int),
            token_final_scales=case.topk_weights,
            fc1_expert_weights=case.w1_fp4.view(torch.long),
            fc2_expert_weights=case.w2_fp4.view(torch.long),
            output_dtype=torch.bfloat16,
            quant_scales=quant_scales,
            input_sf=None,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=1,
            ep_rank=0,
            tune_max_num_tokens=tune_max_num_tokens,
        )
        return output

    return launch


def benchmark_shape(shape: DSv4MoEShape, *, args: argparse.Namespace, device: torch.device, l2_flush):
    clear_tp_moe_caches()
    case = make_case(shape, args=args, device=device)
    route_stats = _routing_stats(case.topk_ids, shape.experts)
    b12x_output = torch.empty_like(case.x)
    flashinfer_output = torch.empty_like(case.x)
    b12x_workspace_launch = make_launch(
        case,
        direct=bool(args.b12x_direct),
        output=b12x_output,
        quant_mode=args.candidate_quant_mode,
        direct_max_m=args.direct_max_m,
        candidate_tile_mn=args.candidate_tile_mn,
        candidate_static_max_active_clusters=args.candidate_static_max_active_clusters,
        candidate_scalar_a1_gscale=args.candidate_scalar_a1_gscale,
        candidate_disable_dsv4_direct=args.candidate_disable_dsv4_direct,
        candidate_static_cutover_pairs=args.candidate_static_cutover_pairs,
        candidate_exact_max_rows_per_expert=args.candidate_exact_max_rows_per_expert,
        candidate_static_vector_scatter=args.candidate_static_vector_scatter,
        candidate_static_vector_scatter_width16=args.candidate_static_vector_scatter_width16,
        candidate_static_share_gated_smem=args.candidate_static_share_gated_smem,
        candidate_static_mma_regs=args.candidate_static_mma_regs,
        candidate_static_exact_mma_m_tiles=args.candidate_static_exact_mma_m_tiles,
        candidate_dsv4_small_m_tile=args.candidate_dsv4_small_m_tile,
        candidate_dsv4_hot_token_reduce=args.candidate_dsv4_hot_token_reduce,
        candidate_static_scatter_last_slice_only=args.candidate_static_scatter_last_slice_only,
        candidate_dynamic_backend=None,
        tp_size=int(args.tp_size),
        tp_rank=int(args.tp_rank),
    )
    flashinfer_launch = make_flashinfer_launch(
        case,
        output=flashinfer_output,
        tp_size=int(args.tp_size),
        tp_rank=int(args.tp_rank),
    )

    b12x_workspace_launch()
    if args.b12x_direct and candidate_changes_backend_plan(args):
        clear_tp_moe_caches()
    flashinfer_launch()
    torch.cuda.synchronize()
    correctness = check_outputs(
        b12x_output,
        flashinfer_output,
        cosine_threshold=float(args.cosine_threshold),
        max_abs_threshold=float(args.max_abs_threshold),
    )

    if args.b12x_direct and candidate_changes_backend_plan(args):
        clear_tp_moe_caches()
    b12x_workspace_launch()
    torch.cuda.synchronize()
    b12x_graph = capture_cuda_graph(b12x_workspace_launch, warmup=args.warmup)
    b12x_stats = bench_cuda_graph(b12x_graph, replays=args.iters, l2_flush=l2_flush)
    flashinfer_graph = capture_cuda_graph(flashinfer_launch, warmup=args.warmup)
    flashinfer_stats = bench_cuda_graph(flashinfer_graph, replays=args.iters, l2_flush=l2_flush)
    b12x_timing = summarize_us(b12x_stats["replay_us"])
    flashinfer_timing = summarize_us(flashinfer_stats["replay_us"])
    return {
        "shape": asdict(shape),
        "active_experts": route_stats.active_experts,
        "max_routes_per_expert": route_stats.max_routes_per_expert,
        "mean_routes_per_active_expert": route_stats.mean_routes_per_active_expert,
        "correctness": asdict(correctness),
        "b12x": asdict(b12x_timing),
        "flashinfer": asdict(flashinfer_timing),
        "b12x_over_flashinfer": b12x_timing.median_us / flashinfer_timing.median_us,
        "flashinfer_over_b12x": flashinfer_timing.median_us / b12x_timing.median_us,
        "passed": correctness.passed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", default="16,32,64")
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-tp", type=int, default=512)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument(
        "--routing-pattern",
        choices=("random", "sequential", "tile_hot", "hot", "hot_extra", "active_pool", "hash_like"),
        default="random",
    )
    parser.add_argument("--routing-active-experts", type=int, default=32)
    parser.add_argument("--routing-tile-tokens", type=int, default=4)
    parser.add_argument("--routing-hash-stride", type=int, default=131)
    parser.add_argument("--routing-hash-delta", type=int, default=17)
    parser.add_argument("--seed", type=int, default=20260511)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--block-scale", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--cosine-threshold", type=float, default=0.999)
    parser.add_argument("--max-abs-threshold", type=float, default=1024.0)
    parser.add_argument(
        "--b12x-direct",
        action="store_true",
        help="Measure the DSv4 direct B12X leg instead of the generic B12X leg.",
    )
    parser.add_argument("--direct-max-m", type=int, default=None)
    parser.add_argument(
        "--candidate-tile-mn",
        type=str,
        default=None,
        help="Set B12X_MOE_TILE_MN only for the B12X direct leg, e.g. 64x128.",
    )
    parser.add_argument(
        "--candidate-static-max-active-clusters",
        type=int,
        default=None,
        help="Set B12X_STATIC_MAX_ACTIVE_CLUSTERS only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-scalar-a1-gscale",
        action="store_true",
        help="Use a scalar FC1 reciprocal input scale only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-disable-dsv4-direct",
        action="store_true",
        help="Disable the exact DSv4 direct gate only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-static-cutover-pairs",
        type=int,
        default=None,
        help="Set B12X_STATIC_COMPACT_CUTOVER_PAIRS only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-exact-max-rows-per-expert",
        type=str,
        default=None,
        help="Set B12X_DSV4_EXACT_MAX_ROWS_PER_EXPERT only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-static-vector-scatter",
        action="store_true",
        help="Set B12X_STATIC_VECTOR_SCATTER=1 only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-static-vector-scatter-width16",
        action="store_true",
        help="Set B12X_STATIC_VECTOR_SCATTER_WIDTH16=1 only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-static-share-gated-smem",
        action="store_true",
        help="Set B12X_STATIC_SHARE_GATED_SMEM=1 only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-static-mma-regs",
        type=int,
        default=None,
        help="Set B12X_STATIC_MMA_REGS only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-static-exact-mma-m-tiles",
        action="store_true",
        help="Set B12X_STATIC_EXACT_MMA_M_TILES=1 only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-dsv4-small-m-tile",
        action="store_true",
        help="Set B12X_MOE_DSV4_SMALL_M_TILE=1 only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-dsv4-hot-token-reduce",
        action="store_true",
        help="Set B12X_DSV4_HOT_TOKEN_REDUCE=1 only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-static-scatter-last-slice-only",
        action="store_true",
        help="Set B12X_STATIC_SCATTER_LAST_SLICE_ONLY=1 only for the B12X direct leg.",
    )
    parser.add_argument(
        "--candidate-quant-mode",
        choices=("nvfp4", "w4a16"),
        default="nvfp4",
        help="Use this B12X quant_mode only for the B12X direct leg.",
    )
    parser.add_argument("--flush-l2", action="store_true", default=True)
    parser.add_argument("--no-flush-l2", action="store_false", dest="flush_l2")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--output-json", type=pathlib.Path)
    parser.add_argument("--output-tsv", type=pathlib.Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = require_sm120()
    torch.set_grad_enabled(False)
    l2_flush = make_l2_flush_fn(args.flush_l2, args.l2_flush_bytes)
    rows = []
    for tokens in _parse_int_list(args.batch_sizes):
        shape = DSv4MoEShape(
            tokens=tokens,
            experts=args.experts,
            hidden=args.hidden,
            intermediate_tp=args.intermediate_tp,
            topk=args.topk,
        )
        row = benchmark_shape(shape, args=args, device=device, l2_flush=l2_flush)
        rows.append(row)
        print(
            f"M={tokens:>3} activeE={row['active_experts']:>3} "
            f"maxR={row['max_routes_per_expert']:>3} "
            f"b12x={row['b12x']['median_us']:8.1f}us "
            f"flashinfer={row['flashinfer']['median_us']:8.1f}us "
            f"b12x/fi={row['b12x_over_flashinfer']:5.3f} "
            f"cos={row['correctness']['cosine']:.6f} "
            f"max_abs={row['correctness']['max_abs']:.3f} "
            f"pass={row['passed']}"
        )

    payload = {
        "benchmark": "dsv4_moe_b12x_vs_flashinfer",
        "args": {
            key: str(value) if isinstance(value, pathlib.Path) else value
            for key, value in vars(args).items()
        },
        "rows": rows,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if args.output_tsv is not None:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w", encoding="utf-8") as handle:
            handle.write(
                "tokens\tactive_experts\tmax_routes_per_expert\t"
                "mean_routes_per_active_expert\tb12x_median_us\t"
                "flashinfer_median_us\tb12x_over_flashinfer\tcosine\tmax_abs\tpassed\n"
            )
            for row in rows:
                handle.write(
                    f"{row['shape']['tokens']}\t{row['active_experts']}\t"
                    f"{row['max_routes_per_expert']}\t"
                    f"{row['mean_routes_per_active_expert']:.3f}\t"
                    f"{row['b12x']['median_us']:.6f}\t"
                    f"{row['flashinfer']['median_us']:.6f}\t"
                    f"{row['b12x_over_flashinfer']:.6f}\t"
                    f"{row['correctness']['cosine']:.9f}\t"
                    f"{row['correctness']['max_abs']:.6f}\t"
                    f"{int(bool(row['passed']))}\n"
                )
    return 0 if all(bool(row["passed"]) for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
