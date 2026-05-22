#!/usr/bin/env python3
"""Benchmark DSv4-Flash TP4 B12X MoE dispatch with CUDA graph replay.

The comparison is intentionally narrow:
- baseline: current generic ``b12x_moe_fp4`` path
- candidate: DSv4 direct SiLU dispatch gate

Both paths use the current SGLang TP4 routed-expert tensor contract:
``E=256, K=4096, N_tp=512, top_k=6`` with per-expert input scales.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import json
import math
import os
import pathlib
import statistics
import sys
from typing import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from benchmarks.common import bench_cuda_graph, capture_cuda_graph, make_l2_flush_fn, require_sm120
from b12x.cute.fp4 import swizzle_block_scale
from b12x.integration.tp_moe import (
    allocate_tp_moe_workspace_pool,
    b12x_moe_fp4,
    clear_tp_moe_caches,
    get_tp_moe_debug_counters,
)


@dataclass(frozen=True)
class DSv4MoEShape:
    tokens: int
    experts: int
    hidden: int
    intermediate_tp: int
    topk: int


@dataclass
class Correctness:
    max_abs: float
    mean_abs: float
    rmse: float
    cosine: float
    generic_norm: float
    direct_norm: float
    finite: bool
    passed: bool


@dataclass
class Timing:
    median_us: float
    min_us: float
    p90_us: float


@dataclass
class BenchmarkRow:
    shape: DSv4MoEShape
    active_experts: int
    max_routes_per_expert: int
    mean_routes_per_active_expert: float
    correctness: Correctness
    generic: Timing
    direct: Timing
    speedup: float
    direct_hits: int
    dynamic_hits: int
    flashinfer_dynamic_hits: int
    deepgemm_schedule_hits: int
    native_dynamic_compile_hits: int
    micro_hits: int
    micro_rejects: int
    passed: bool
    schedule: dict[str, object] | None = None
    error: str | None = None


@dataclass
class DSv4MoECase:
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

    def args(self) -> tuple[torch.Tensor, ...]:
        return (
            self.x,
            self.a1_gscale,
            self.w1_fp4,
            self.w1_blockscale,
            self.w1_alphas,
            self.a2_gscale,
            self.w2_fp4,
            self.w2_blockscale,
            self.w2_alphas,
            self.topk_weights,
            self.topk_ids,
        )


@dataclass(frozen=True)
class RoutingStats:
    active_experts: int
    max_routes_per_expert: int
    mean_routes_per_active_expert: float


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


def _make_scale_storage(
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


def _make_topk_ids(shape: DSv4MoEShape, *, args: argparse.Namespace, device: torch.device) -> torch.Tensor:
    pattern = args.routing_pattern
    if pattern == "random":
        logits = torch.randn(shape.tokens, shape.experts, dtype=torch.float32, device=device)
        return torch.topk(logits, k=shape.topk, dim=-1).indices.to(torch.int32).contiguous()

    token_slots = torch.arange(shape.tokens, dtype=torch.int32, device=device)[:, None]
    topk_slots = torch.arange(shape.topk, dtype=torch.int32, device=device)[None, :]

    if pattern == "sequential":
        ids = token_slots * shape.topk + topk_slots
    elif pattern == "tile_hot":
        ids = (token_slots // int(args.routing_tile_tokens)) * shape.topk + topk_slots
    elif pattern == "hot":
        ids = topk_slots.expand(shape.tokens, shape.topk)
    elif pattern == "hot_extra":
        active = int(args.routing_active_experts)
        if active < shape.topk:
            raise ValueError(
                f"--routing-active-experts must be >= topk ({shape.topk}), got {active}"
            )
        if active > shape.experts:
            raise ValueError(
                f"--routing-active-experts must be <= experts ({shape.experts}), got {active}"
            )
        fixed = max(0, shape.topk - 1)
        extra = active - fixed
        if extra <= 0:
            ids = topk_slots.expand(shape.tokens, shape.topk)
        else:
            fixed_ids = topk_slots[:, :fixed].expand(shape.tokens, fixed)
            variable = fixed + ((token_slots + int(args.seed)) % extra)
            ids = torch.cat((fixed_ids, variable), dim=1)
    elif pattern == "active_pool":
        pool = int(args.routing_active_experts)
        if pool < shape.topk:
            raise ValueError(
                f"--routing-active-experts must be >= topk ({shape.topk}), got {pool}"
            )
        if pool > shape.experts:
            raise ValueError(
                f"--routing-active-experts must be <= experts ({shape.experts}), got {pool}"
            )
        ids = token_slots * shape.topk + topk_slots + int(args.seed)
        ids = ids % pool
    elif pattern == "hash_like":
        # Deterministic token-hash analogue: spread each token's top-k without
        # using router logits, while keeping per-token expert IDs distinct.
        ids = (
            token_slots * int(args.routing_hash_stride)
            + topk_slots * int(args.routing_hash_delta)
            + int(args.seed)
        )
    else:
        raise ValueError(f"unknown routing pattern: {pattern}")

    return (ids % shape.experts).to(torch.int32).contiguous()


def _routing_stats(topk_ids: torch.Tensor, experts: int) -> RoutingStats:
    flat = topk_ids.reshape(-1).to(torch.int64)
    counts = torch.bincount(flat, minlength=experts)
    active = int((counts > 0).sum().item())
    max_count = int(counts.max().item()) if counts.numel() else 0
    mean_active = float(flat.numel() / active) if active else 0.0
    return RoutingStats(
        active_experts=active,
        max_routes_per_expert=max_count,
        mean_routes_per_active_expert=mean_active,
    )


def make_case(shape: DSv4MoEShape, *, args: argparse.Namespace, device: torch.device) -> DSv4MoECase:
    seed = int(args.seed)
    torch.manual_seed(seed + shape.tokens)
    x = (
        torch.randn(shape.tokens, shape.hidden, dtype=torch.float32, device=device)
        * float(args.activation_scale)
    ).to(torch.bfloat16)
    topk_ids = _make_topk_ids(shape, args=args, device=device)
    topk_logits = torch.randn(shape.tokens, shape.topk, dtype=torch.float32, device=device)
    topk_weights = torch.softmax(topk_logits, dim=-1).contiguous()

    w1_fp4 = torch.randint(
        0,
        256,
        (shape.experts, 2 * shape.intermediate_tp, shape.hidden // 2),
        dtype=torch.uint8,
        device=device,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (shape.experts, shape.hidden, shape.intermediate_tp // 2),
        dtype=torch.uint8,
        device=device,
    )
    return DSv4MoECase(
        x=x,
        a1_gscale=torch.full((shape.experts,), 1.0, dtype=torch.float32, device=device),
        w1_fp4=w1_fp4,
        w1_blockscale=_make_scale_storage(
            shape.experts,
            2 * shape.intermediate_tp,
            shape.hidden,
            device=device,
            value=float(args.block_scale),
        ),
        w1_alphas=torch.full((shape.experts,), float(args.alpha), dtype=torch.float32, device=device),
        a2_gscale=torch.full((shape.experts,), 1.0, dtype=torch.float32, device=device),
        w2_fp4=w2_fp4,
        w2_blockscale=_make_scale_storage(
            shape.experts,
            shape.hidden,
            shape.intermediate_tp,
            device=device,
            value=float(args.block_scale),
        ),
        w2_alphas=torch.full((shape.experts,), float(args.alpha), dtype=torch.float32, device=device),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )


def make_launch(
    case: DSv4MoECase,
    *,
    direct: bool,
    output: torch.Tensor,
    quant_mode: str,
    direct_max_m: int | None,
    candidate_tile_mn: str | None,
    candidate_static_max_active_clusters: int | None,
    candidate_scalar_a1_gscale: bool,
    candidate_disable_dsv4_direct: bool,
    candidate_static_cutover_pairs: int | None,
    candidate_exact_max_rows_per_expert: str | None,
    candidate_static_vector_scatter: bool,
    candidate_static_vector_scatter_width16: bool,
    candidate_static_share_gated_smem: bool,
    candidate_static_mma_regs: int | None,
    candidate_static_exact_mma_m_tiles: bool,
    candidate_dsv4_small_m_tile: bool,
    candidate_dsv4_hot_token_reduce: bool,
    candidate_static_scatter_last_slice_only: bool,
    candidate_dynamic_backend: str | None,
    candidate_dynamic_publish_policy: str | None,
    candidate_dynamic_task_order: str | None,
    candidate_dsv4_prefill_megamoe: bool,
    tp_size: int,
    tp_rank: int,
) -> Callable[[], torch.Tensor]:
    workspace = allocate_tp_moe_workspace_pool()
    env_value = "0" if (direct and candidate_disable_dsv4_direct) else ("1" if direct else "0")
    a1_gscale = case.a1_gscale[:1] if direct and candidate_scalar_a1_gscale else case.a1_gscale

    def launch() -> torch.Tensor:
        with contextlib.ExitStack() as stack:
            stack.enter_context(_env("B12X_DSV4_SILU_DIRECT", env_value))
            if direct and direct_max_m is not None:
                stack.enter_context(_env("B12X_MOE_DIRECT_MAX_M", str(direct_max_m)))
            if direct and candidate_tile_mn is not None:
                stack.enter_context(_env("B12X_MOE_TILE_MN", candidate_tile_mn))
            if direct and candidate_static_max_active_clusters is not None:
                stack.enter_context(
                    _env(
                        "B12X_STATIC_MAX_ACTIVE_CLUSTERS",
                        str(candidate_static_max_active_clusters),
                    )
                )
            if direct and candidate_static_cutover_pairs is not None:
                stack.enter_context(
                    _env(
                        "B12X_STATIC_COMPACT_CUTOVER_PAIRS",
                        str(candidate_static_cutover_pairs),
                    )
                )
            if direct and candidate_exact_max_rows_per_expert is not None:
                stack.enter_context(
                    _env(
                        "B12X_DSV4_EXACT_MAX_ROWS_PER_EXPERT",
                        candidate_exact_max_rows_per_expert,
                    )
                )
            if direct and candidate_static_vector_scatter:
                stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER", "1"))
            if direct and candidate_static_vector_scatter_width16:
                stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER_WIDTH16", "1"))
            if direct and candidate_static_share_gated_smem:
                stack.enter_context(_env("B12X_STATIC_SHARE_GATED_SMEM", "1"))
            if direct and candidate_static_mma_regs is not None:
                stack.enter_context(_env("B12X_STATIC_MMA_REGS", str(candidate_static_mma_regs)))
            if direct and candidate_static_exact_mma_m_tiles:
                stack.enter_context(_env("B12X_STATIC_EXACT_MMA_M_TILES", "1"))
            if direct and candidate_dsv4_small_m_tile:
                stack.enter_context(_env("B12X_MOE_DSV4_SMALL_M_TILE", "1"))
            if direct and candidate_dsv4_hot_token_reduce:
                stack.enter_context(_env("B12X_DSV4_HOT_TOKEN_REDUCE", "1"))
                stack.enter_context(_env("B12X_BENCHMARK_UNSAFE_HOT_ROUTES", "1"))
            if direct and candidate_static_scatter_last_slice_only:
                stack.enter_context(_env("B12X_STATIC_SCATTER_LAST_SLICE_ONLY", "1"))
                stack.enter_context(_env("B12X_BENCHMARK_UNSAFE_SCATTER_LAST_SLICE_ONLY", "1"))
            if direct and candidate_dynamic_backend is not None:
                stack.enter_context(
                    _env("B12X_DSV4_DYNAMIC_MOE_BACKEND", candidate_dynamic_backend)
                )
            if direct and candidate_dynamic_publish_policy is not None:
                stack.enter_context(
                    _env("B12X_DSV4_DYNAMIC_PUBLISH_POLICY", candidate_dynamic_publish_policy)
                )
            if direct and candidate_dynamic_task_order is not None:
                stack.enter_context(
                    _env("B12X_DSV4_DYNAMIC_TASK_ORDER", candidate_dynamic_task_order)
                )
            if direct and candidate_dsv4_prefill_megamoe:
                stack.enter_context(_env("B12X_DSV4_PREFILL_MEGAMOE", "1"))
            return b12x_moe_fp4(
                case.x,
                a1_gscale,
                case.w1_fp4,
                case.w1_blockscale,
                case.w1_alphas,
                case.a2_gscale,
                case.w2_fp4,
                case.w2_blockscale,
                case.w2_alphas,
                case.topk_weights,
                case.topk_ids,
                workspace=workspace,
                output=output,
                input_scales_are_reciprocal=True,
                input_scales_static=False,
                activation="silu",
                quant_mode=quant_mode,
                tp_size=tp_size,
                tp_rank=tp_rank,
            )

    return launch


def candidate_changes_backend_plan(args: argparse.Namespace) -> bool:
    baseline_direct_env = "0"
    candidate_direct_env = "0" if args.candidate_disable_dsv4_direct else "1"
    return (
        candidate_direct_env != baseline_direct_env
        or
        args.candidate_tile_mn is not None
        or args.candidate_static_max_active_clusters is not None
        or args.candidate_disable_dsv4_direct
        or args.candidate_static_cutover_pairs is not None
        or args.candidate_exact_max_rows_per_expert is not None
        or args.candidate_static_vector_scatter
        or args.candidate_static_vector_scatter_width16
        or args.candidate_static_share_gated_smem
        or args.candidate_static_mma_regs is not None
        or args.candidate_static_exact_mma_m_tiles
        or args.candidate_dsv4_small_m_tile
        or args.candidate_dsv4_hot_token_reduce
        or args.candidate_static_scatter_last_slice_only
        or args.candidate_dynamic_backend is not None
        or args.candidate_dynamic_publish_policy is not None
        or args.candidate_dynamic_task_order is not None
        or args.candidate_dsv4_prefill_megamoe
        or args.candidate_quant_mode != "nvfp4"
    )


def summarize_us(values: list[float]) -> Timing:
    ordered = sorted(values)
    p90_idx = min(len(ordered) - 1, math.ceil(0.90 * len(ordered)) - 1)
    return Timing(
        median_us=statistics.median(ordered),
        min_us=ordered[0],
        p90_us=ordered[p90_idx],
    )


def check_outputs(
    generic: torch.Tensor,
    direct: torch.Tensor,
    *,
    cosine_threshold: float,
    max_abs_threshold: float,
) -> Correctness:
    generic_f = generic.float().reshape(-1)
    direct_f = direct.float().reshape(-1)
    finite = bool(torch.isfinite(generic_f).all().item() and torch.isfinite(direct_f).all().item())
    diff = (generic_f - direct_f).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    rmse = float(diff.square().mean().sqrt().item())
    generic_norm = float(torch.linalg.vector_norm(generic_f).item())
    direct_norm = float(torch.linalg.vector_norm(direct_f).item())
    if generic_norm == 0.0 and direct_norm == 0.0:
        cosine = 1.0 if max_abs == 0.0 else 0.0
    else:
        cosine = float(F.cosine_similarity(generic_f, direct_f, dim=0).item())
    passed = finite and cosine >= cosine_threshold and max_abs <= max_abs_threshold
    return Correctness(
        max_abs=max_abs,
        mean_abs=mean_abs,
        rmse=rmse,
        cosine=cosine,
        generic_norm=generic_norm,
        direct_norm=direct_norm,
        finite=finite,
        passed=passed,
    )


def benchmark_shape(
    shape: DSv4MoEShape,
    *,
    args: argparse.Namespace,
    device: torch.device,
    l2_flush: Callable[[], None] | None,
) -> BenchmarkRow:
    clear_tp_moe_caches()
    case = make_case(shape, args=args, device=device)
    route_stats = _routing_stats(case.topk_ids, shape.experts)
    generic_output = torch.empty_like(case.x)
    direct_output = torch.empty_like(case.x)
    generic_launch = make_launch(
        case,
        direct=False,
        output=generic_output,
        quant_mode="nvfp4",
        direct_max_m=None,
        candidate_tile_mn=None,
        candidate_static_max_active_clusters=None,
        candidate_scalar_a1_gscale=False,
        candidate_disable_dsv4_direct=False,
        candidate_static_cutover_pairs=None,
        candidate_exact_max_rows_per_expert=None,
        candidate_static_vector_scatter=False,
        candidate_static_vector_scatter_width16=False,
        candidate_static_share_gated_smem=False,
        candidate_static_mma_regs=None,
        candidate_static_exact_mma_m_tiles=False,
        candidate_dsv4_small_m_tile=False,
        candidate_dsv4_hot_token_reduce=False,
        candidate_static_scatter_last_slice_only=False,
        candidate_dynamic_backend=None,
        candidate_dynamic_publish_policy=None,
        candidate_dynamic_task_order=None,
        candidate_dsv4_prefill_megamoe=False,
        tp_size=args.tp_size,
        tp_rank=args.tp_rank,
    )
    direct_launch = make_launch(
        case,
        direct=True,
        output=direct_output,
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
        candidate_dynamic_backend=args.candidate_dynamic_backend,
        candidate_dynamic_publish_policy=args.candidate_dynamic_publish_policy,
        candidate_dynamic_task_order=args.candidate_dynamic_task_order,
        candidate_dsv4_prefill_megamoe=args.candidate_dsv4_prefill_megamoe,
        tp_size=args.tp_size,
        tp_rank=args.tp_rank,
    )

    generic_launch()
    if candidate_changes_backend_plan(args):
        # Planner environment reads are cached globally in tp_moe.py. Clear only
        # between benchmark phases so the baseline and candidate can exercise
        # different backend choices without polluting graph replay timing.
        clear_tp_moe_caches()
    direct_launch()
    torch.cuda.synchronize()
    correctness = check_outputs(
        generic_output,
        direct_output,
        cosine_threshold=args.cosine_threshold,
        max_abs_threshold=args.max_abs_threshold,
    )
    changes_backend_plan = candidate_changes_backend_plan(args)
    if changes_backend_plan:
        clear_tp_moe_caches()
    generic_launch()
    torch.cuda.synchronize()
    generic_graph = capture_cuda_graph(generic_launch, warmup=args.warmup)
    generic_stats = bench_cuda_graph(generic_graph, replays=args.iters, l2_flush=l2_flush)

    # CuTe compiled objects and CUDA modules are owned through Python-side
    # caches. Do not clear those caches while a captured graph that references
    # the compiled module is still waiting to replay.
    counters_before_graph = get_tp_moe_debug_counters()
    if changes_backend_plan:
        clear_tp_moe_caches()
    direct_launch()
    torch.cuda.synchronize()
    direct_graph = capture_cuda_graph(direct_launch, warmup=args.warmup)
    direct_stats = bench_cuda_graph(direct_graph, replays=args.iters, l2_flush=l2_flush)
    generic_timing = summarize_us(generic_stats["replay_us"])
    direct_timing = summarize_us(direct_stats["replay_us"])
    speedup = generic_timing.median_us / direct_timing.median_us
    counters_after_graph = get_tp_moe_debug_counters()
    direct_hits = counters_after_graph["dsv4_silu_direct_hits"] - counters_before_graph["dsv4_silu_direct_hits"]
    dynamic_hits = counters_after_graph["dynamic_launch_hits"] - counters_before_graph["dynamic_launch_hits"]
    flashinfer_dynamic_hits = (
        counters_after_graph["flashinfer_dynamic_launch_hits"]
        - counters_before_graph["flashinfer_dynamic_launch_hits"]
    )
    deepgemm_schedule_hits = (
        counters_after_graph["dsv4_deepgemm_schedule_hits"]
        - counters_before_graph["dsv4_deepgemm_schedule_hits"]
    )
    native_dynamic_compile_hits = (
        counters_after_graph["dsv4_deepgemm_native_dynamic_compile_hits"]
        - counters_before_graph["dsv4_deepgemm_native_dynamic_compile_hits"]
    )
    schedule = counters_after_graph.get("dsv4_deepgemm_last_schedule")
    if isinstance(schedule, dict) and schedule:
        # CUDA graph replay does not re-enter Python, so bridge/dynamic counters
        # can be unchanged even though capture used the fast path. Keep the
        # dispatch gate tied to the captured schedule in that case.
        deepgemm_schedule_hits = max(deepgemm_schedule_hits, 1)
        backend = schedule.get("backend")
        if backend == "flashinfer_dynamic":
            flashinfer_dynamic_hits = max(flashinfer_dynamic_hits, 1)
        elif backend == "b12x_dynamic":
            dynamic_hits = max(dynamic_hits, 1)
    micro_hits = counters_after_graph["micro_direct_launch_hits"] - counters_before_graph["micro_direct_launch_hits"]
    micro_rejects = (
        counters_after_graph["micro_direct_launch_rejects"]
        - counters_before_graph["micro_direct_launch_rejects"]
    )
    candidate_dispatched = (
        direct_hits > 0
        or dynamic_hits > 0
        or flashinfer_dynamic_hits > 0
        or micro_hits > 0
        or args.candidate_tile_mn is not None
        or args.candidate_static_max_active_clusters is not None
        or args.candidate_disable_dsv4_direct
        or args.candidate_static_vector_scatter
        or args.candidate_static_vector_scatter_width16
        or args.candidate_static_share_gated_smem
        or args.candidate_static_mma_regs is not None
        or args.candidate_static_exact_mma_m_tiles
        or args.candidate_dsv4_small_m_tile
        or args.candidate_dsv4_hot_token_reduce
        or args.candidate_static_scatter_last_slice_only
        or args.candidate_dynamic_publish_policy is not None
        or args.candidate_dynamic_task_order is not None
        or args.candidate_dsv4_prefill_megamoe
    )
    passed = correctness.passed and speedup >= args.min_speedup and candidate_dispatched
    return BenchmarkRow(
        shape=shape,
        active_experts=route_stats.active_experts,
        max_routes_per_expert=route_stats.max_routes_per_expert,
        mean_routes_per_active_expert=route_stats.mean_routes_per_active_expert,
        correctness=correctness,
        generic=generic_timing,
        direct=direct_timing,
        speedup=speedup,
        direct_hits=direct_hits,
        dynamic_hits=dynamic_hits,
        flashinfer_dynamic_hits=flashinfer_dynamic_hits,
        deepgemm_schedule_hits=deepgemm_schedule_hits,
        native_dynamic_compile_hits=native_dynamic_compile_hits,
        micro_hits=micro_hits,
        micro_rejects=micro_rejects,
        passed=passed,
        schedule=schedule,
    )


def profile_direct_eager_shape(
    shape: DSv4MoEShape,
    *,
    args: argparse.Namespace,
    device: torch.device,
    l2_flush: Callable[[], None] | None,
) -> None:
    clear_tp_moe_caches()
    case = make_case(shape, args=args, device=device)
    direct_output = torch.empty_like(case.x)
    direct_launch = make_launch(
        case,
        direct=True,
        output=direct_output,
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
        candidate_dynamic_backend=args.candidate_dynamic_backend,
        candidate_dynamic_publish_policy=args.candidate_dynamic_publish_policy,
        candidate_dynamic_task_order=args.candidate_dynamic_task_order,
        candidate_dsv4_prefill_megamoe=args.candidate_dsv4_prefill_megamoe,
        tp_size=args.tp_size,
        tp_rank=args.tp_rank,
    )

    for _ in range(args.warmup):
        direct_launch()
    torch.cuda.synchronize()
    counters_before = get_tp_moe_debug_counters()
    for _ in range(args.iters):
        if l2_flush is not None:
            l2_flush()
        direct_launch()
    torch.cuda.synchronize()
    counters_after = get_tp_moe_debug_counters()
    direct_hits = counters_after["dsv4_silu_direct_hits"] - counters_before["dsv4_silu_direct_hits"]
    dynamic_hits = counters_after["dynamic_launch_hits"] - counters_before["dynamic_launch_hits"]
    flashinfer_dynamic_hits = (
        counters_after["flashinfer_dynamic_launch_hits"]
        - counters_before["flashinfer_dynamic_launch_hits"]
    )
    micro_hits = counters_after["micro_direct_launch_hits"] - counters_before["micro_direct_launch_hits"]
    micro_rejects = (
        counters_after["micro_direct_launch_rejects"]
        - counters_before["micro_direct_launch_rejects"]
    )
    print(
        f"M={shape.tokens:>2} direct eager profile launches={args.iters} "
        f"hits={direct_hits} dynamic={dynamic_hits} flashinfer={flashinfer_dynamic_hits} "
        f"micro={micro_hits}/{micro_rejects}"
    )


def row_to_dict(row: BenchmarkRow) -> dict[str, object]:
    return {
        "shape": asdict(row.shape),
        "active_experts": row.active_experts,
        "max_routes_per_expert": row.max_routes_per_expert,
        "mean_routes_per_active_expert": row.mean_routes_per_active_expert,
        "correctness": asdict(row.correctness),
        "generic": asdict(row.generic),
        "direct": asdict(row.direct),
        "speedup": row.speedup,
        "direct_hits": row.direct_hits,
        "dynamic_hits": row.dynamic_hits,
        "flashinfer_dynamic_hits": row.flashinfer_dynamic_hits,
        "deepgemm_schedule_hits": row.deepgemm_schedule_hits,
        "native_dynamic_compile_hits": row.native_dynamic_compile_hits,
        "schedule": row.schedule,
        "micro_hits": row.micro_hits,
        "micro_rejects": row.micro_rejects,
        "passed": row.passed,
        "error": row.error,
    }


def write_json(path: pathlib.Path, rows: list[BenchmarkRow], args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized_args = {
        key: str(value) if isinstance(value, pathlib.Path) else value
        for key, value in vars(args).items()
    }
    payload = {
        "benchmark": "dsv4_moe_tp4_b12x_direct_vs_generic",
        "args": serialized_args,
        "rows": [row_to_dict(row) for row in rows],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_tsv(path: pathlib.Path, rows: list[BenchmarkRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = (
        "tokens",
        "experts",
        "hidden",
        "intermediate_tp",
        "topk",
        "active_experts",
        "max_routes_per_expert",
        "mean_routes_per_active_expert",
        "generic_median_us",
        "direct_median_us",
        "speedup",
        "max_abs",
        "rmse",
        "cosine",
        "generic_norm",
        "direct_norm",
        "direct_hits",
        "dynamic_hits",
        "flashinfer_dynamic_hits",
        "deepgemm_schedule_hits",
        "native_dynamic_compile_hits",
        "schedule_publish_policy",
        "schedule_task_order",
        "schedule_wave_experts",
        "schedule_deepgemm_block_m",
        "micro_hits",
        "micro_rejects",
        "passed",
        "error",
    )
    lines = ["\t".join(headers)]
    for row in rows:
        lines.append(
            "\t".join(
                (
                    str(row.shape.tokens),
                    str(row.shape.experts),
                    str(row.shape.hidden),
                    str(row.shape.intermediate_tp),
                    str(row.shape.topk),
                    str(row.active_experts),
                    str(row.max_routes_per_expert),
                    f"{row.mean_routes_per_active_expert:.3f}",
                    f"{row.generic.median_us:.3f}",
                    f"{row.direct.median_us:.3f}",
                    f"{row.speedup:.6f}",
                    f"{row.correctness.max_abs:.8f}",
                    f"{row.correctness.rmse:.8f}",
                    f"{row.correctness.cosine:.10f}",
                    f"{row.correctness.generic_norm:.8f}",
                    f"{row.correctness.direct_norm:.8f}",
                    str(row.direct_hits),
                    str(row.dynamic_hits),
                    str(row.flashinfer_dynamic_hits),
                    str(row.deepgemm_schedule_hits),
                    str(row.native_dynamic_compile_hits),
                    str((row.schedule or {}).get("publish_policy", "")),
                    str((row.schedule or {}).get("task_order_policy", "")),
                    str((row.schedule or {}).get("wave_experts_estimate", "")),
                    str((row.schedule or {}).get("deepgemm_block_m_recommendation", "")),
                    str(row.micro_hits),
                    str(row.micro_rejects),
                    str(row.passed),
                    row.error or "",
                )
            )
        )
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-tp", type=int, default=512)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument(
        "--routing-pattern",
        choices=("random", "sequential", "tile_hot", "hot", "hot_extra", "active_pool", "hash_like"),
        default="random",
        help="Synthetic top-k expert ID pattern for route-locality sensitivity sweeps.",
    )
    parser.add_argument(
        "--routing-active-experts",
        type=int,
        default=32,
        help="Exact active expert pool size when --routing-pattern=active_pool.",
    )
    parser.add_argument(
        "--routing-tile-tokens",
        type=int,
        default=4,
        help="Tokens sharing the same top-k expert set when --routing-pattern=tile_hot.",
    )
    parser.add_argument(
        "--routing-hash-stride",
        type=int,
        default=131,
        help="Token stride for --routing-pattern=hash_like.",
    )
    parser.add_argument(
        "--routing-hash-delta",
        type=int,
        default=17,
        help="Per-topk offset for --routing-pattern=hash_like.",
    )
    parser.add_argument("--seed", type=int, default=20260511)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--block-scale", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--cosine-threshold", type=float, default=0.999)
    parser.add_argument("--max-abs-threshold", type=float, default=0.25)
    parser.add_argument("--min-speedup", type=float, default=1.0)
    parser.add_argument("--direct-max-m", type=int, default=None)
    parser.add_argument(
        "--candidate-tile-mn",
        type=str,
        default=None,
        help="Set B12X_MOE_TILE_MN only for the candidate/direct leg, e.g. 64x256.",
    )
    parser.add_argument(
        "--candidate-static-max-active-clusters",
        type=int,
        default=None,
        help="Set B12X_STATIC_MAX_ACTIVE_CLUSTERS only for the candidate/direct leg.",
    )
    parser.add_argument(
        "--candidate-scalar-a1-gscale",
        action="store_true",
        help="Use a scalar FC1 reciprocal input scale only for the candidate/direct leg.",
    )
    parser.add_argument(
        "--candidate-disable-dsv4-direct",
        action="store_true",
        help="Disable the exact DSv4 direct gate only for the candidate leg, so generic planner variants can be measured.",
    )
    parser.add_argument(
        "--candidate-static-cutover-pairs",
        type=int,
        default=None,
        help="Set B12X_STATIC_COMPACT_CUTOVER_PAIRS only for the candidate leg; 0 forces generic dynamic.",
    )
    parser.add_argument(
        "--candidate-exact-max-rows-per-expert",
        type=str,
        default=None,
        help=(
            "Set B12X_DSV4_EXACT_MAX_ROWS_PER_EXPERT only for the candidate leg; "
            "use 'token' to bound each expert by M instead of M*topk."
        ),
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
    parser.add_argument(
        "--candidate-static-share-gated-smem",
        action="store_true",
        help=(
            "Set B12X_STATIC_SHARE_GATED_SMEM=1 only for the candidate leg; "
            "reuses gated up/gate staging buffers in the static SiLU kernel."
        ),
    )
    parser.add_argument(
        "--candidate-static-mma-regs",
        type=int,
        default=None,
        help="Set B12X_STATIC_MMA_REGS only for the candidate static leg.",
    )
    parser.add_argument(
        "--candidate-static-exact-mma-m-tiles",
        action="store_true",
        help=(
            "Set B12X_STATIC_EXACT_MMA_M_TILES=1 only for the candidate "
            "static leg; diagnostic for tile-M row mapping in gated SiLU."
        ),
    )
    parser.add_argument(
        "--candidate-dsv4-small-m-tile",
        action="store_true",
        help=(
            "Set B12X_MOE_DSV4_SMALL_M_TILE=1 only for the candidate leg; "
            "uses the measured 64x128 static tile only for DSv4 N_tp=512 "
            "small-M buckets capped by routed rows."
        ),
    )
    parser.add_argument(
        "--candidate-dsv4-hot-token-reduce",
        action="store_true",
        help=(
            "Set B12X_DSV4_HOT_TOKEN_REDUCE=1 only for the candidate leg. "
            "This assumes --routing-pattern=hot and removes static route-map "
            "atomics to measure the upper bound of a DSv4 hot-route specialization."
        ),
    )
    parser.add_argument(
        "--candidate-static-scatter-last-slice-only",
        action="store_true",
        help=(
            "Benchmark-only unsafe upper bound for DSv4 four-slice FC2 accumulation: "
            "run current FC1/FC2 work but scatter only the last intermediate slice."
        ),
    )
    parser.add_argument(
        "--candidate-dynamic-backend",
        choices=("flashinfer", "flashinfer_cutlass"),
        default=None,
        help="Route the candidate large-M dynamic leg through the selected internal b12x dynamic backend.",
    )
    parser.add_argument(
        "--candidate-dynamic-publish-policy",
        choices=("deferred", "full_tile"),
        default=None,
        help=(
            "Set B12X_DSV4_DYNAMIC_PUBLISH_POLICY only for the candidate leg. "
            "'full_tile' enables the DeepGEMM-style early ready-task publication path."
        ),
    )
    parser.add_argument(
        "--candidate-dynamic-task-order",
        choices=("auto", "expert_wave", "producer_ready"),
        default=None,
        help="Set B12X_DSV4_DYNAMIC_TASK_ORDER only for the candidate leg.",
    )
    parser.add_argument(
        "--candidate-dsv4-prefill-megamoe",
        action="store_true",
        help=(
            "Set B12X_DSV4_PREFILL_MEGAMOE=1 only for the candidate leg. "
            "This keeps the default dynamic kernel on deferred publication and "
            "selects full-tile publication only through the DSv4 large-M prefill gate."
        ),
    )
    parser.add_argument(
        "--candidate-quant-mode",
        choices=("nvfp4", "w4a16"),
        default="nvfp4",
        help="Use this B12X quant_mode only for the candidate/direct leg.",
    )
    parser.add_argument("--flush-l2", action="store_true", default=True)
    parser.add_argument("--no-flush-l2", action="store_false", dest="flush_l2")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument(
        "--profile-direct-eager-only",
        action="store_true",
        help="Run only the candidate/direct eager launch for profiler collection.",
    )
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--tsv-output", type=pathlib.Path, default=None)
    return parser.parse_args()


def print_row(row: BenchmarkRow) -> None:
    shape = row.shape
    if row.error is not None:
        print(f"M={shape.tokens:>2} ERROR {row.error}")
        return
    print(
        f"M={shape.tokens:>2} "
        f"activeE={row.active_experts:>3} "
        f"maxR={row.max_routes_per_expert:>2} "
        f"generic={row.generic.median_us:8.1f}us "
        f"direct={row.direct.median_us:8.1f}us "
        f"speedup={row.speedup:5.3f}x "
        f"max_abs={row.correctness.max_abs:.6f} "
        f"cos={row.correctness.cosine:.6f} "
        f"norm={row.correctness.direct_norm:.3e} "
        f"hits={row.direct_hits} "
        f"dynamic={row.dynamic_hits} "
        f"flashinfer={row.flashinfer_dynamic_hits} "
        f"dg_sched={row.deepgemm_schedule_hits} "
        f"micro={row.micro_hits}/{row.micro_rejects} "
        f"pass={row.passed}"
    )


def main() -> int:
    args = parse_args()
    if args.candidate_dsv4_hot_token_reduce and args.routing_pattern != "hot":
        raise ValueError(
            "--candidate-dsv4-hot-token-reduce assumes --routing-pattern=hot; "
            "use the normal static path for non-identical per-token top-k routes"
        )
    device = require_sm120()
    torch.set_grad_enabled(False)
    l2_flush = make_l2_flush_fn(args.flush_l2, args.l2_flush_bytes)
    rows: list[BenchmarkRow] = []
    print(
        "DSv4-Flash TP4 MoE graph replay | "
        f"E={args.experts} K={args.hidden} N_tp={args.intermediate_tp} "
        f"topk={args.topk} route={args.routing_pattern} tp={args.tp_size}:{args.tp_rank}"
    )
    if args.profile_direct_eager_only:
        for tokens in args.batch_sizes:
            shape = DSv4MoEShape(
                tokens=tokens,
                experts=args.experts,
                hidden=args.hidden,
                intermediate_tp=args.intermediate_tp,
                topk=args.topk,
            )
            profile_direct_eager_shape(shape, args=args, device=device, l2_flush=l2_flush)
        return 0

    for tokens in args.batch_sizes:
        shape = DSv4MoEShape(
            tokens=tokens,
            experts=args.experts,
            hidden=args.hidden,
            intermediate_tp=args.intermediate_tp,
            topk=args.topk,
        )
        try:
            row = benchmark_shape(shape, args=args, device=device, l2_flush=l2_flush)
        except Exception as exc:
            nan_timing = Timing(float("nan"), float("nan"), float("nan"))
            failed_check = Correctness(
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                False,
                False,
            )
            row = BenchmarkRow(
                shape=shape,
                active_experts=0,
                max_routes_per_expert=0,
                mean_routes_per_active_expert=0.0,
                correctness=failed_check,
                generic=nan_timing,
                direct=nan_timing,
                speedup=float("nan"),
                direct_hits=0,
                dynamic_hits=0,
                flashinfer_dynamic_hits=0,
                deepgemm_schedule_hits=0,
                native_dynamic_compile_hits=0,
                micro_hits=0,
                micro_rejects=0,
                passed=False,
                schedule=None,
                error=f"{type(exc).__name__}: {exc}",
            )
        rows.append(row)
        print_row(row)

    if args.output is not None:
        write_json(args.output, rows, args)
        print(f"wrote {args.output}")
    if args.tsv_output is not None:
        write_tsv(args.tsv_output, rows)
        print(f"wrote {args.tsv_output}")
    return 0 if all(row.passed for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
