#!/usr/bin/env python3
"""Microbenchmark a DSv4 grouped-FC2 split candidate.

This is a gate for the proposed two-phase DSv4 MoE dataflow:

1. materialize activated FC1 rows as grouped NVFP4, one group per active expert
2. run grouped FC2 with the existing B12X dense FP4 GEMM
3. scatter one weighted contribution per routed expert back to token output

The benchmark deliberately compares this *phase-2 only* cost with the current
full fused B12X DSv4 MoE kernel for the same routed shape. If phase 2 alone is
not materially faster than the incumbent full MoE path, a production split
kernel cannot plausibly help C16 decode.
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

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import Int32
from cutlass.cute.runtime import from_dlpack

from benchmarks.common import bench_cuda_graph, capture_cuda_graph, make_l2_flush_fn, require_sm120
from benchmarks.benchmark_dsv4_moe import DSv4MoEShape, make_case
from b12x.cute.fp4 import (
    align_up,
    as_grouped_scale_view,
    get_ptr_as_int64,
    quantize_grouped_nvfp4_torch,
    scatter_add_v4_bf16x2,
)
from b12x.cute.utils import current_cuda_stream
from b12x.gemm.dense import dense_gemm
from b12x.integration.tp_moe import allocate_tp_moe_workspace_pool, b12x_moe_fp4, clear_tp_moe_caches


DSV4_HIDDEN = 4096
DSV4_INTERMEDIATE_TP = 512
DSV4_TOPK = 6
DSV4_EXPERTS = 256


def _to_cute_tensor(x: torch.Tensor, dtype) -> cute.Tensor:
    tensor = from_dlpack(x, assumed_align=16)
    tensor.element_type = dtype
    return tensor


def _empty_grouped_view(
    rows: int,
    cols: int,
    groups: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return torch.empty((groups, rows, cols), dtype=dtype, device=device).permute(1, 2, 0)


def _zeros_grouped_view(
    rows: int,
    cols: int,
    groups: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return torch.zeros((groups, rows, cols), dtype=dtype, device=device).permute(1, 2, 0)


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


@dataclass(frozen=True)
class Timing:
    median_us: float
    min_us: float
    p90_us: float


@dataclass(frozen=True)
class Correctness:
    max_abs: float
    mean_abs: float
    rmse: float
    cosine: float
    finite: bool
    passed: bool


@dataclass(frozen=True)
class Row:
    tokens: int
    active_experts: int
    max_rows_per_expert: int
    full_moe: Timing
    grouped_fc2_scatter: Timing
    grouped_fc2_owner: Timing
    grouped_fc2_only: Timing
    routed_scatter_only: Timing
    routed_owner_only: Timing
    phase2_vs_full_speedup: float
    owner_phase2_vs_full_speedup: float
    owner_phase2_vs_atomic_phase2_speedup: float
    dense_plus_scatter_us: float
    dense_plus_owner_us: float
    scatter_correctness: Correctness
    owner_correctness: Correctness
    promotion_candidate: bool
    owner_promotion_candidate: bool
    composed_export_owner: Timing | None = None
    composed_vs_full_speedup: float | None = None
    composed_correctness: Correctness | None = None
    composed_promotion_candidate: bool = False
    static_export_debug: dict[str, object] | None = None


def _summarize(values: list[float]) -> Timing:
    ordered = sorted(values)
    p90_idx = min(len(ordered) - 1, math.ceil(0.90 * len(ordered)) - 1)
    return Timing(
        median_us=statistics.median(ordered),
        min_us=ordered[0],
        p90_us=ordered[p90_idx],
    )


def _routing_plan(
    *,
    tokens: int,
    topk: int,
    active_experts: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    token_slots = torch.arange(tokens, dtype=torch.int32, device=device)[:, None]
    topk_slots = torch.arange(topk, dtype=torch.int32, device=device)[None, :]
    topk_ids = (token_slots * topk + topk_slots + int(seed)) % int(active_experts)
    logits = torch.randn(tokens, topk, dtype=torch.float32, device=device)
    topk_weights = torch.softmax(logits, dim=-1).contiguous()
    route_rows = torch.empty_like(topk_ids)

    row_counts = torch.zeros(active_experts, dtype=torch.int32, device=device)
    counts = torch.bincount(topk_ids.reshape(-1).to(torch.int64), minlength=active_experts)
    row_counts.copy_(counts.to(torch.int32))
    max_rows = int(counts.max().item())
    token_map = torch.full((active_experts, max_rows), 0, dtype=torch.int32, device=device)
    token_weights = torch.zeros((active_experts, max_rows), dtype=torch.float32, device=device)

    ids_cpu = topk_ids.detach().cpu().reshape(-1).tolist()
    weights_cpu = topk_weights.detach().cpu().reshape(-1).tolist()
    write_rows = [0 for _ in range(active_experts)]
    token_map_cpu = torch.zeros((active_experts, max_rows), dtype=torch.int32)
    token_weights_cpu = torch.zeros((active_experts, max_rows), dtype=torch.float32)
    route_rows_cpu = torch.zeros((tokens, topk), dtype=torch.int32)
    for pair_idx, expert_idx in enumerate(ids_cpu):
        row = write_rows[int(expert_idx)]
        write_rows[int(expert_idx)] += 1
        token = pair_idx // topk
        slot = pair_idx - token * topk
        token_map_cpu[int(expert_idx), row] = token
        token_weights_cpu[int(expert_idx), row] = float(weights_cpu[pair_idx])
        route_rows_cpu[token, slot] = row
    token_map.copy_(token_map_cpu.to(device=device, non_blocking=True))
    token_weights.copy_(token_weights_cpu.to(device=device, non_blocking=True))
    route_rows.copy_(route_rows_cpu.to(device=device, non_blocking=True))
    return row_counts, token_map, token_weights, topk_ids.contiguous(), route_rows.contiguous(), topk_weights


def _route_metadata_from_topk(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    active_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mirror static MoE's first-seen global-expert to local-expert compaction."""
    if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError(
            "topk_ids/topk_weights must have matching rank-2 shapes, got "
            f"{tuple(topk_ids.shape)} and {tuple(topk_weights.shape)}"
        )
    device = topk_ids.device
    tokens, topk = topk_ids.shape
    ids_cpu = topk_ids.detach().cpu().reshape(-1).tolist()
    weights_cpu = topk_weights.detach().cpu().reshape(-1).tolist()

    active_ids: list[int] = []
    local_by_global: dict[int, int] = {}
    route_experts_cpu = torch.empty((tokens, topk), dtype=torch.int32)
    route_rows_cpu = torch.empty((tokens, topk), dtype=torch.int32)
    row_counts_list = [0 for _ in range(active_experts)]
    token_slots: list[list[int]] = [[] for _ in range(active_experts)]
    weight_slots: list[list[float]] = [[] for _ in range(active_experts)]

    for pair_idx, expert_idx_raw in enumerate(ids_cpu):
        expert_idx = int(expert_idx_raw)
        local_idx = local_by_global.get(expert_idx)
        if local_idx is None:
            local_idx = len(active_ids)
            if local_idx >= active_experts:
                raise ValueError(
                    f"routing touched more than {active_experts} active experts"
                )
            local_by_global[expert_idx] = local_idx
            active_ids.append(expert_idx)
        token = pair_idx // topk
        slot = pair_idx - token * topk
        row = row_counts_list[local_idx]
        row_counts_list[local_idx] = row + 1
        token_slots[local_idx].append(token)
        weight_slots[local_idx].append(float(weights_cpu[pair_idx]))
        route_experts_cpu[token, slot] = local_idx
        route_rows_cpu[token, slot] = row

    if len(active_ids) != active_experts:
        raise ValueError(
            f"expected exactly {active_experts} active experts, got {len(active_ids)}"
        )
    max_rows = max(row_counts_list) if row_counts_list else 0
    row_counts_cpu = torch.tensor(row_counts_list, dtype=torch.int32)
    token_map_cpu = torch.zeros((active_experts, max_rows), dtype=torch.int32)
    token_weights_cpu = torch.zeros((active_experts, max_rows), dtype=torch.float32)
    for local_idx in range(active_experts):
        rows = row_counts_list[local_idx]
        if rows == 0:
            continue
        token_map_cpu[local_idx, :rows] = torch.tensor(token_slots[local_idx], dtype=torch.int32)
        token_weights_cpu[local_idx, :rows] = torch.tensor(weight_slots[local_idx], dtype=torch.float32)

    return (
        row_counts_cpu.to(device=device, non_blocking=True),
        token_map_cpu.to(device=device, non_blocking=True),
        token_weights_cpu.to(device=device, non_blocking=True),
        route_experts_cpu.to(device=device, non_blocking=True).contiguous(),
        route_rows_cpu.to(device=device, non_blocking=True).contiguous(),
        topk_weights.contiguous(),
        torch.tensor(active_ids, dtype=torch.int64, device=device),
    )


class RoutedScatterBench:
    def __init__(
        self,
        *,
        tokens: int,
        hidden: int,
        active_experts: int,
        max_rows: int,
        threads: int,
    ):
        if hidden % 8 != 0:
            raise ValueError("hidden must be divisible by 8")
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.active_experts = int(active_experts)
        self.max_rows = int(max_rows)
        self.threads = int(threads)
        self.vectors_per_row = hidden // 8
        self.total_vectors = active_experts * max_rows * self.vectors_per_row

    @cute.jit
    def __call__(
        self,
        down: cute.Tensor,
        row_counts: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        output: cute.Tensor,
        stream: cuda.CUstream,
    ):
        grid_x = cute.ceil_div(self.total_vectors, self.threads)
        self.kernel(down, row_counts, token_map, token_weights, output).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        down: cute.Tensor,
        row_counts: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        output: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        idx = Int32(bidx) * Int32(self.threads) + Int32(tidx)
        stride = Int32(gdim_x) * Int32(self.threads)
        vectors_per_row = Int32(self.vectors_per_row)
        vectors_per_expert = Int32(self.max_rows * self.vectors_per_row)

        while idx < Int32(self.total_vectors):
            expert_idx = idx // vectors_per_expert
            expert_rem = idx - expert_idx * vectors_per_expert
            row = expert_rem // vectors_per_row
            vector_col = expert_rem - row * vectors_per_row
            col = vector_col * Int32(8)

            if row < row_counts[expert_idx]:
                token = token_map[expert_idx, row]
                route_weight = token_weights[expert_idx, row].to(cutlass.Float32)
                v0 = route_weight * cutlass.Float32(down[row, col, expert_idx])
                v1 = route_weight * cutlass.Float32(down[row, col + Int32(1), expert_idx])
                v2 = route_weight * cutlass.Float32(down[row, col + Int32(2), expert_idx])
                v3 = route_weight * cutlass.Float32(down[row, col + Int32(3), expert_idx])
                v4 = route_weight * cutlass.Float32(down[row, col + Int32(4), expert_idx])
                v5 = route_weight * cutlass.Float32(down[row, col + Int32(5), expert_idx])
                v6 = route_weight * cutlass.Float32(down[row, col + Int32(6), expert_idx])
                v7 = route_weight * cutlass.Float32(down[row, col + Int32(7), expert_idx])
                scatter_add_v4_bf16x2(
                    get_ptr_as_int64(output, token * Int32(self.hidden) + col),
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7,
                )
            idx += stride


class RoutedOutputOwnerBench:
    def __init__(
        self,
        *,
        tokens: int,
        hidden: int,
        topk: int,
        threads: int,
    ):
        if hidden % 8 != 0:
            raise ValueError("hidden must be divisible by 8")
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.topk = int(topk)
        self.threads = int(threads)
        self.vectors_per_row = hidden // 8
        self.total_vectors = tokens * self.vectors_per_row

    @cute.jit
    def __call__(
        self,
        down: cute.Tensor,
        route_experts: cute.Tensor,
        route_rows: cute.Tensor,
        route_weights: cute.Tensor,
        output: cute.Tensor,
        stream: cuda.CUstream,
    ):
        grid_x = cute.ceil_div(self.total_vectors, self.threads)
        self.kernel(down, route_experts, route_rows, route_weights, output).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        down: cute.Tensor,
        route_experts: cute.Tensor,
        route_rows: cute.Tensor,
        route_weights: cute.Tensor,
        output: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        idx = Int32(bidx) * Int32(self.threads) + Int32(tidx)
        stride = Int32(gdim_x) * Int32(self.threads)
        vectors_per_row = Int32(self.vectors_per_row)

        while idx < Int32(self.total_vectors):
            token = idx // vectors_per_row
            vector_col = idx - token * vectors_per_row
            col = vector_col * Int32(8)

            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            acc2 = cutlass.Float32(0.0)
            acc3 = cutlass.Float32(0.0)
            acc4 = cutlass.Float32(0.0)
            acc5 = cutlass.Float32(0.0)
            acc6 = cutlass.Float32(0.0)
            acc7 = cutlass.Float32(0.0)
            for slot in cutlass.range_constexpr(self.topk):
                expert_idx = route_experts[token, slot].to(Int32)
                row = route_rows[token, slot].to(Int32)
                weight = route_weights[token, slot].to(cutlass.Float32)
                acc0 += weight * cutlass.Float32(down[row, col, expert_idx])
                acc1 += weight * cutlass.Float32(down[row, col + Int32(1), expert_idx])
                acc2 += weight * cutlass.Float32(down[row, col + Int32(2), expert_idx])
                acc3 += weight * cutlass.Float32(down[row, col + Int32(3), expert_idx])
                acc4 += weight * cutlass.Float32(down[row, col + Int32(4), expert_idx])
                acc5 += weight * cutlass.Float32(down[row, col + Int32(5), expert_idx])
                acc6 += weight * cutlass.Float32(down[row, col + Int32(6), expert_idx])
                acc7 += weight * cutlass.Float32(down[row, col + Int32(7), expert_idx])

            output[token, col] = acc0.to(cutlass.BFloat16)
            output[token, col + Int32(1)] = acc1.to(cutlass.BFloat16)
            output[token, col + Int32(2)] = acc2.to(cutlass.BFloat16)
            output[token, col + Int32(3)] = acc3.to(cutlass.BFloat16)
            output[token, col + Int32(4)] = acc4.to(cutlass.BFloat16)
            output[token, col + Int32(5)] = acc5.to(cutlass.BFloat16)
            output[token, col + Int32(6)] = acc6.to(cutlass.BFloat16)
            output[token, col + Int32(7)] = acc7.to(cutlass.BFloat16)
            idx += stride


def _compile_scatter(
    *,
    tokens: int,
    hidden: int,
    active_experts: int,
    max_rows: int,
    threads: int,
    down: torch.Tensor,
    row_counts: torch.Tensor,
    token_map: torch.Tensor,
    token_weights: torch.Tensor,
    output: torch.Tensor,
):
    bench = RoutedScatterBench(
        tokens=tokens,
        hidden=hidden,
        active_experts=active_experts,
        max_rows=max_rows,
        threads=threads,
    )
    return cute.compile(
        bench,
        _to_cute_tensor(down, cutlass.BFloat16),
        _to_cute_tensor(row_counts, cutlass.Int32),
        _to_cute_tensor(token_map, cutlass.Int32),
        _to_cute_tensor(token_weights, cutlass.Float32),
        _to_cute_tensor(output, cutlass.BFloat16),
        current_cuda_stream(),
    )


def _compile_owner(
    *,
    tokens: int,
    hidden: int,
    topk: int,
    threads: int,
    down: torch.Tensor,
    route_experts: torch.Tensor,
    route_rows: torch.Tensor,
    route_weights: torch.Tensor,
    output: torch.Tensor,
):
    bench = RoutedOutputOwnerBench(
        tokens=tokens,
        hidden=hidden,
        topk=topk,
        threads=threads,
    )
    return cute.compile(
        bench,
        _to_cute_tensor(down, cutlass.BFloat16),
        _to_cute_tensor(route_experts, cutlass.Int32),
        _to_cute_tensor(route_rows, cutlass.Int32),
        _to_cute_tensor(route_weights, cutlass.Float32),
        _to_cute_tensor(output, cutlass.BFloat16),
        current_cuda_stream(),
    )


def _scatter_correctness(
    down: torch.Tensor,
    row_counts: torch.Tensor,
    token_map: torch.Tensor,
    token_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    threshold: float,
) -> Correctness:
    ref = torch.zeros_like(output, dtype=torch.float32)
    active_experts = row_counts.numel()
    for expert_idx in range(active_experts):
        rows = int(row_counts[expert_idx].item())
        if rows <= 0:
            continue
        tokens = token_map[expert_idx, :rows].to(torch.long)
        weights = token_weights[expert_idx, :rows].float().unsqueeze(1)
        ref.index_add_(0, tokens, down[:rows, :, expert_idx].float() * weights)
    ref_bf16 = ref.to(torch.bfloat16)
    got = output
    diff = (ref_bf16.float() - got.float()).abs()
    ref_f = ref_bf16.float().reshape(-1)
    got_f = got.float().reshape(-1)
    finite = bool(torch.isfinite(ref_f).all().item() and torch.isfinite(got_f).all().item())
    cosine = float(F.cosine_similarity(ref_f, got_f, dim=0).item())
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    rmse = float(diff.square().mean().sqrt().item())
    return Correctness(
        max_abs=max_abs,
        mean_abs=mean_abs,
        rmse=rmse,
        cosine=cosine,
        finite=finite,
        passed=finite and max_abs <= threshold and cosine >= 0.999,
    )


def _output_correctness(
    ref: torch.Tensor,
    got: torch.Tensor,
    *,
    threshold: float,
) -> Correctness:
    diff = (ref.float() - got.float()).abs()
    ref_f = ref.float().reshape(-1)
    got_f = got.float().reshape(-1)
    finite = bool(torch.isfinite(ref_f).all().item() and torch.isfinite(got_f).all().item())
    cosine = float(F.cosine_similarity(ref_f, got_f, dim=0).item())
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    rmse = float(diff.square().mean().sqrt().item())
    return Correctness(
        max_abs=max_abs,
        mean_abs=mean_abs,
        rmse=rmse,
        cosine=cosine,
        finite=finite,
        passed=finite and max_abs <= threshold and cosine >= 0.999,
    )


def _make_local_input_source(
    x: torch.Tensor,
    row_counts: torch.Tensor,
    token_map: torch.Tensor,
) -> torch.Tensor:
    active_experts = int(row_counts.numel())
    max_rows = int(row_counts.max().item()) if active_experts else 0
    source = torch.zeros(
        (active_experts, max_rows, x.shape[1]),
        dtype=x.dtype,
        device=x.device,
    )
    for expert_idx in range(active_experts):
        rows = int(row_counts[expert_idx].item())
        if rows <= 0:
            continue
        tokens = token_map[expert_idx, :rows].to(torch.long)
        source[expert_idx, :rows] = x.index_select(0, tokens)
    return source


def _make_token_major_export(
    local_packed: torch.Tensor,
    row_counts: torch.Tensor,
    token_map: torch.Tensor,
    *,
    tokens: int,
) -> torch.Tensor:
    export = _zeros_grouped_view(
        tokens,
        local_packed.shape[1],
        local_packed.shape[2],
        dtype=local_packed.dtype,
        device=local_packed.device,
    )
    for expert_idx in range(int(row_counts.numel())):
        rows = int(row_counts[expert_idx].item())
        if rows <= 0:
            continue
        token_idx = token_map[expert_idx, :rows].to(torch.long)
        export[token_idx, :, expert_idx] = local_packed[:rows, :, expert_idx]
    return export


def _packed_export_mismatch(
    ref: torch.Tensor,
    got: torch.Tensor,
    route_experts: torch.Tensor,
) -> dict[str, object]:
    compared_got = got
    if ref.shape != got.shape and (
        got.ndim == ref.ndim
        and got.shape[0] >= ref.shape[0]
        and tuple(got.shape[1:]) == tuple(ref.shape[1:])
    ):
        compared_got = got[: ref.shape[0]]
    if ref.shape != compared_got.shape:
        return {
            "shape_match": False,
            "ref_shape": list(ref.shape),
            "got_shape": list(got.shape),
        }
    tokens, packed_cols, _ = ref.shape
    total = 0
    mismatches = 0
    first_mismatch: dict[str, int] | None = None
    for token_idx in range(tokens):
        experts = route_experts[token_idx].detach().cpu().tolist()
        for expert_idx_raw in experts:
            expert_idx = int(expert_idx_raw)
            ref_row = ref[token_idx, :, expert_idx]
            got_row = compared_got[token_idx, :, expert_idx]
            neq = ref_row != got_row
            count = int(neq.sum().item())
            if count and first_mismatch is None:
                col = int(torch.nonzero(neq, as_tuple=False)[0].item())
                first_mismatch = {
                    "token": token_idx,
                    "expert": expert_idx,
                    "packed_col": col,
                    "ref_byte": int(ref_row[col].item()),
                    "got_byte": int(got_row[col].item()),
                }
            mismatches += count
            total += packed_cols
    return {
        "shape_match": True,
        "mismatched_bytes": mismatches,
        "total_compared_bytes": total,
        "mismatch_rate": (float(mismatches) / float(total)) if total else 0.0,
        "first_mismatch": first_mismatch,
    }


def _static_export_reference_debug(
    *,
    case,
    args: argparse.Namespace,
    tokens: int,
    max_rows: int,
    row_counts: torch.Tensor,
    token_map: torch.Tensor,
    token_weights: torch.Tensor,
    route_experts: torch.Tensor,
    active_ids: torch.Tensor,
    w2_fp4_compact: torch.Tensor,
    w2_scale_compact: torch.Tensor,
    activation_packed: torch.Tensor,
    full_output: torch.Tensor,
    scatter_compiled,
    alpha: torch.Tensor,
) -> dict[str, object]:
    local_input = _make_local_input_source(case.x, row_counts, token_map)
    input_gscale = torch.ones(int(row_counts.numel()), dtype=torch.float32, device=case.x.device)
    input_fp4, input_sf = quantize_grouped_nvfp4_torch(
        local_input,
        row_counts,
        input_gscale,
    )
    w13_fp4_compact = case.w1_fp4.index_select(0, active_ids).permute(1, 2, 0)
    w13_scale_storage = case.w1_blockscale.index_select(0, active_ids).contiguous()
    w13_scale_compact = as_grouped_scale_view(
        w13_scale_storage.view(torch.uint8),
        2 * DSV4_INTERMEDIATE_TP,
        DSV4_HIDDEN,
    )
    fc1_out = _empty_grouped_view(
        max_rows,
        2 * DSV4_INTERMEDIATE_TP,
        args.active_experts,
        dtype=torch.bfloat16,
        device=case.x.device,
    )
    dense_gemm(
        (input_fp4, input_sf),
        (w13_fp4_compact, w13_scale_compact),
        out=fc1_out,
        alpha=alpha,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        mma_tiler_mn=tuple(args.fc2_tile_mn),
    )
    first_half = fc1_out[:, :DSV4_INTERMEDIATE_TP, :].permute(2, 0, 1).contiguous()
    second_half = fc1_out[:, DSV4_INTERMEDIATE_TP:, :].permute(2, 0, 1).contiguous()

    def run_activation_reference(up: torch.Tensor, gate: torch.Tensor) -> tuple[Correctness, dict[str, object]]:
        activated = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        local_activation_fp4, local_activation_sf = quantize_grouped_nvfp4_torch(
            activated,
            row_counts,
            input_gscale,
        )
        ref_down_out = _empty_grouped_view(
            max_rows,
            DSV4_HIDDEN,
            args.active_experts,
            dtype=torch.bfloat16,
            device=case.x.device,
        )
        ref_scatter_out = torch.empty_like(full_output)
        dense_gemm(
            (local_activation_fp4, local_activation_sf),
            (w2_fp4_compact, w2_scale_compact),
            out=ref_down_out,
            alpha=alpha,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            mma_tiler_mn=tuple(args.fc2_tile_mn),
        )
        ref_scatter_out.zero_()
        scatter_compiled(
            _to_cute_tensor(ref_down_out, cutlass.BFloat16),
            _to_cute_tensor(row_counts, cutlass.Int32),
            _to_cute_tensor(token_map, cutlass.Int32),
            _to_cute_tensor(token_weights, cutlass.Float32),
            _to_cute_tensor(ref_scatter_out, cutlass.BFloat16),
            current_cuda_stream(),
        )
        torch.cuda.synchronize()
        ref_correctness = _output_correctness(
            full_output,
            ref_scatter_out,
            threshold=args.max_abs_threshold,
        )
        ref_export_packed = _make_token_major_export(
            local_activation_fp4,
            row_counts,
            token_map,
            tokens=tokens,
        )
        mismatch = _packed_export_mismatch(
            ref_export_packed,
            activation_packed,
            route_experts,
        )
        return ref_correctness, mismatch

    normal_correctness, normal_mismatch = run_activation_reference(
        up=first_half,
        gate=second_half,
    )
    swapped_correctness, swapped_mismatch = run_activation_reference(
        up=second_half,
        gate=first_half,
    )
    active_ids_list = [int(x) for x in active_ids.detach().cpu().tolist()]
    return {
        "active_ids": active_ids_list,
        "active_ids_match_compact_axis": active_ids_list == list(range(args.active_experts)),
        "reference_local_dense_correctness": asdict(normal_correctness),
        "reference_local_dense_swapped_halves_correctness": asdict(swapped_correctness),
        "export_packed_vs_reference": normal_mismatch,
        "export_packed_vs_swapped_reference": swapped_mismatch,
    }


def _time_graph(fn, *, warmup: int, iters: int, l2_flush) -> Timing:
    graph = capture_cuda_graph(fn, warmup=warmup)
    stats = bench_cuda_graph(graph, replays=iters, l2_flush=l2_flush)
    return _summarize(stats["replay_us"])


def _make_full_moe_launch(
    case,
    *,
    args: argparse.Namespace,
    output: torch.Tensor,
    workspace,
):
    def launch():
        with contextlib.ExitStack() as stack:
            stack.enter_context(_env("B12X_DSV4_SILU_DIRECT", "1"))
            stack.enter_context(_env("B12X_MOE_DIRECT_MAX_M", str(args.direct_max_m)))
            stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER", "1"))
            stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER_WIDTH16", "1"))
            stack.enter_context(_env("B12X_DSV4_EXACT_MAX_ROWS_PER_EXPERT", "token"))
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


def _benchmark_full_moe_case(
    case,
    *,
    args: argparse.Namespace,
    l2_flush,
) -> tuple[Timing, torch.Tensor]:
    output = torch.empty_like(case.x)
    workspace = allocate_tp_moe_workspace_pool()
    launch = _make_full_moe_launch(case, args=args, output=output, workspace=workspace)
    clear_tp_moe_caches()
    launch()
    torch.cuda.synchronize()
    timing = _time_graph(launch, warmup=args.warmup, iters=args.iters, l2_flush=l2_flush)
    return timing, output


def _benchmark_full_moe(tokens: int, *, args: argparse.Namespace, device: torch.device, l2_flush) -> Timing:
    shape = DSv4MoEShape(
        tokens=tokens,
        experts=DSV4_EXPERTS,
        hidden=DSV4_HIDDEN,
        intermediate_tp=DSV4_INTERMEDIATE_TP,
        topk=DSV4_TOPK,
    )
    case = make_case(shape, args=args, device=device)
    timing, _ = _benchmark_full_moe_case(case, args=args, l2_flush=l2_flush)
    return timing


def benchmark_shape(tokens: int, *, args: argparse.Namespace, device: torch.device, l2_flush) -> Row:
    shape = DSv4MoEShape(
        tokens=tokens,
        experts=DSV4_EXPERTS,
        hidden=DSV4_HIDDEN,
        intermediate_tp=DSV4_INTERMEDIATE_TP,
        topk=DSV4_TOPK,
    )
    case = make_case(shape, args=args, device=device)
    (
        row_counts,
        token_map,
        token_weights,
        route_experts,
        route_rows,
        route_weights,
        active_ids,
    ) = _route_metadata_from_topk(
        case.topk_ids,
        case.topk_weights,
        active_experts=args.active_experts,
    )
    max_rows = int(row_counts.max().item())

    activated_source = (
        torch.randn(args.active_experts, max_rows, DSV4_INTERMEDIATE_TP, dtype=torch.float32, device=device)
        * float(args.activation_scale)
    ).to(torch.bfloat16)
    w2_source = (
        torch.randn(args.active_experts, DSV4_HIDDEN, DSV4_INTERMEDIATE_TP, dtype=torch.float32, device=device)
        * float(args.weight_scale)
    ).to(torch.bfloat16)
    global_scale = torch.ones(args.active_experts, dtype=torch.float32, device=device)
    activated_fp4, activated_sf = quantize_grouped_nvfp4_torch(activated_source, row_counts, global_scale)
    w2_row_counts = torch.full((args.active_experts,), DSV4_HIDDEN, dtype=torch.int32, device=device)
    w2_fp4, w2_sf = quantize_grouped_nvfp4_torch(w2_source, w2_row_counts, global_scale)
    alpha = torch.ones(1, dtype=torch.float32, device=device)

    down_out = _empty_grouped_view(
        max_rows,
        DSV4_HIDDEN,
        args.active_experts,
        dtype=torch.bfloat16,
        device=device,
    )
    scatter_out = torch.empty((tokens, DSV4_HIDDEN), dtype=torch.bfloat16, device=device)
    owner_out = torch.empty_like(scatter_out)
    scatter_compiled = _compile_scatter(
        tokens=tokens,
        hidden=DSV4_HIDDEN,
        active_experts=args.active_experts,
        max_rows=max_rows,
        threads=args.scatter_threads,
        down=down_out,
        row_counts=row_counts,
        token_map=token_map,
        token_weights=token_weights,
        output=scatter_out,
    )
    owner_compiled = _compile_owner(
        tokens=tokens,
        hidden=DSV4_HIDDEN,
        topk=DSV4_TOPK,
        threads=args.scatter_threads,
        down=down_out,
        route_experts=route_experts,
        route_rows=route_rows,
        route_weights=route_weights,
        output=owner_out,
    )

    def phase2_launch():
        dense_gemm(
            (activated_fp4, activated_sf),
            (w2_fp4, w2_sf),
            out=down_out,
            alpha=alpha,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            mma_tiler_mn=tuple(args.fc2_tile_mn),
        )
        scatter_out.zero_()
        scatter_compiled(
            _to_cute_tensor(down_out, cutlass.BFloat16),
            _to_cute_tensor(row_counts, cutlass.Int32),
            _to_cute_tensor(token_map, cutlass.Int32),
            _to_cute_tensor(token_weights, cutlass.Float32),
            _to_cute_tensor(scatter_out, cutlass.BFloat16),
            current_cuda_stream(),
        )

    def phase2_owner_launch():
        dense_gemm(
            (activated_fp4, activated_sf),
            (w2_fp4, w2_sf),
            out=down_out,
            alpha=alpha,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            mma_tiler_mn=tuple(args.fc2_tile_mn),
        )
        owner_compiled(
            _to_cute_tensor(down_out, cutlass.BFloat16),
            _to_cute_tensor(route_experts, cutlass.Int32),
            _to_cute_tensor(route_rows, cutlass.Int32),
            _to_cute_tensor(route_weights, cutlass.Float32),
            _to_cute_tensor(owner_out, cutlass.BFloat16),
            current_cuda_stream(),
        )

    def fc2_only_launch():
        dense_gemm(
            (activated_fp4, activated_sf),
            (w2_fp4, w2_sf),
            out=down_out,
            alpha=alpha,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            mma_tiler_mn=tuple(args.fc2_tile_mn),
        )

    def scatter_only_launch():
        scatter_out.zero_()
        scatter_compiled(
            _to_cute_tensor(down_out, cutlass.BFloat16),
            _to_cute_tensor(row_counts, cutlass.Int32),
            _to_cute_tensor(token_map, cutlass.Int32),
            _to_cute_tensor(token_weights, cutlass.Float32),
            _to_cute_tensor(scatter_out, cutlass.BFloat16),
            current_cuda_stream(),
        )

    def owner_only_launch():
        owner_compiled(
            _to_cute_tensor(down_out, cutlass.BFloat16),
            _to_cute_tensor(route_experts, cutlass.Int32),
            _to_cute_tensor(route_rows, cutlass.Int32),
            _to_cute_tensor(route_weights, cutlass.Float32),
            _to_cute_tensor(owner_out, cutlass.BFloat16),
            current_cuda_stream(),
        )

    # Warm compile/cache before measuring either graph.
    phase2_launch()
    phase2_owner_launch()
    torch.cuda.synchronize()
    scatter_correctness = _scatter_correctness(
        down_out,
        row_counts,
        token_map,
        token_weights,
        scatter_out,
        threshold=args.max_abs_threshold,
    )
    owner_correctness = _scatter_correctness(
        down_out,
        row_counts,
        token_map,
        token_weights,
        owner_out,
        threshold=args.max_abs_threshold,
    )
    phase2 = _time_graph(phase2_launch, warmup=args.warmup, iters=args.iters, l2_flush=l2_flush)
    phase2_owner = _time_graph(phase2_owner_launch, warmup=args.warmup, iters=args.iters, l2_flush=l2_flush)
    fc2_only = _time_graph(fc2_only_launch, warmup=args.warmup, iters=args.iters, l2_flush=l2_flush)
    scatter_only = _time_graph(
        scatter_only_launch,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )
    owner_only = _time_graph(
        owner_only_launch,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush=l2_flush,
    )
    full_moe, full_output = _benchmark_full_moe_case(case, args=args, l2_flush=l2_flush)
    composed_owner = None
    composed_correctness = None
    composed_speedup = None
    composed_promotion_candidate = False
    static_export_debug = None
    if args.include_static_export_composed:
        # The current static compact workspace allocates one logical row lane
        # per routed token/expert pair. The export kernel writes token-indexed
        # rows into that workspace, so the split benchmark must provide the
        # full workspace row shape even though the owner reducer only consumes
        # the first `tokens` rows.
        export_max_rows = tokens * DSV4_TOPK
        rows_pad = align_up(export_max_rows, 128)
        cols_pad = align_up(DSV4_INTERMEDIATE_TP // 16, 4)
        activation_packed = _empty_grouped_view(
            export_max_rows,
            DSV4_INTERMEDIATE_TP // 2,
            args.active_experts,
            dtype=torch.uint8,
            device=device,
        )
        activation_scale_storage = torch.empty(
            (args.active_experts, rows_pad, cols_pad),
            dtype=torch.uint8,
            device=device,
        )
        activation_packed.zero_()
        finite_scale_byte = int(
            torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=device)
            .view(torch.uint8)
            .item()
        )
        activation_scale_storage.fill_(finite_scale_byte)
        activation_scale = as_grouped_scale_view(
            activation_scale_storage,
            export_max_rows,
            DSV4_INTERMEDIATE_TP,
        )
        if int(case.topk_ids.max().item()) >= int(args.active_experts):
            raise ValueError(
                "static export composed benchmark requires active expert IDs "
                "to fit the compact global-expert axis"
            )
        export_expert_ids = torch.arange(args.active_experts, dtype=torch.int64, device=device)
        composed_route_experts = case.topk_ids.to(torch.int32).contiguous()
        composed_route_rows = (
            torch.arange(tokens, dtype=torch.int32, device=device)[:, None]
            .expand(tokens, DSV4_TOPK)
            .contiguous()
        )
        composed_route_weights = case.topk_weights.contiguous()
        w2_fp4_compact = case.w2_fp4.index_select(0, export_expert_ids).permute(1, 2, 0)
        w2_scale_storage = case.w2_blockscale.index_select(0, export_expert_ids).contiguous()
        w2_scale_compact = as_grouped_scale_view(
            w2_scale_storage.view(torch.uint8),
            DSV4_HIDDEN,
            DSV4_INTERMEDIATE_TP,
        )
        composed_down_out = _empty_grouped_view(
            export_max_rows,
            DSV4_HIDDEN,
            args.active_experts,
            dtype=torch.bfloat16,
            device=device,
        )
        composed_owner_out = torch.empty_like(full_output)
        composed_dummy_output = torch.empty_like(full_output)
        composed_workspace = allocate_tp_moe_workspace_pool()
        composed_owner_compiled = _compile_owner(
            tokens=tokens,
            hidden=DSV4_HIDDEN,
            topk=DSV4_TOPK,
            threads=args.scatter_threads,
            down=composed_down_out,
            route_experts=composed_route_experts,
            route_rows=composed_route_rows,
            route_weights=composed_route_weights,
            output=composed_owner_out,
        )

        def composed_owner_launch():
            with contextlib.ExitStack() as stack:
                stack.enter_context(_env("B12X_DSV4_SILU_DIRECT", "1"))
                stack.enter_context(_env("B12X_MOE_DIRECT_MAX_M", str(args.direct_max_m)))
                stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER", "1"))
                stack.enter_context(_env("B12X_STATIC_VECTOR_SCATTER_WIDTH16", "1"))
                stack.enter_context(_env("B12X_DSV4_EXACT_MAX_ROWS_PER_EXPERT", "token"))
                stack.enter_context(_env("B12X_STATIC_SKIP_FC2", "1"))
                stack.enter_context(_env("B12X_BENCHMARK_UNSAFE_SKIP_FC2", "1"))
                stack.enter_context(_env("B12X_STATIC_EXPORT_ACTIVATION", "1"))
                stack.enter_context(_env("B12X_BENCHMARK_UNSAFE_EXPORT_ACTIVATION", "1"))
                stack.enter_context(_env("B12X_STATIC_EXPORT_EXPERTS", str(args.active_experts)))
                b12x_moe_fp4(
                    *case.args(),
                    workspace=composed_workspace,
                    output=composed_dummy_output,
                    input_scales_are_reciprocal=True,
                    input_scales_static=False,
                    activation="silu",
                    quant_mode="nvfp4",
                    activation_export=(activation_packed, activation_scale_storage.view(-1)),
                )
            dense_gemm(
                (activation_packed, activation_scale),
                (w2_fp4_compact, w2_scale_compact),
                out=composed_down_out,
                alpha=alpha,
                ab_dtype="float4_e2m1fn",
                sf_dtype="float8_e4m3fn",
                c_dtype="bfloat16",
                sf_vec_size=16,
                mma_tiler_mn=tuple(args.fc2_tile_mn),
            )
            composed_owner_compiled(
                _to_cute_tensor(composed_down_out, cutlass.BFloat16),
                _to_cute_tensor(composed_route_experts, cutlass.Int32),
                _to_cute_tensor(composed_route_rows, cutlass.Int32),
                _to_cute_tensor(composed_route_weights, cutlass.Float32),
                _to_cute_tensor(composed_owner_out, cutlass.BFloat16),
                current_cuda_stream(),
            )

        clear_tp_moe_caches()
        composed_owner_launch()
        torch.cuda.synchronize()
        composed_correctness = _output_correctness(
            full_output,
            composed_owner_out,
            threshold=args.max_abs_threshold,
        )
        composed_owner = _time_graph(
            composed_owner_launch,
            warmup=args.warmup,
            iters=args.iters,
            l2_flush=l2_flush,
        )
        composed_speedup = full_moe.median_us / composed_owner.median_us
        composed_promotion_candidate = bool(
            composed_correctness.passed
            and composed_speedup >= float(args.min_composed_vs_full_speedup)
        )
        if args.debug_static_export_reference:
            static_export_debug = _static_export_reference_debug(
                case=case,
                args=args,
                tokens=tokens,
                max_rows=max_rows,
                row_counts=row_counts,
                token_map=token_map,
                token_weights=token_weights,
                route_experts=composed_route_experts,
                active_ids=active_ids,
                w2_fp4_compact=w2_fp4_compact,
                w2_scale_compact=w2_scale_compact,
                activation_packed=activation_packed,
                full_output=full_output,
                scatter_compiled=scatter_compiled,
                alpha=alpha,
            )
    speedup = full_moe.median_us / phase2.median_us
    owner_speedup = full_moe.median_us / phase2_owner.median_us
    owner_vs_atomic_speedup = phase2.median_us / phase2_owner.median_us
    promotion_candidate = bool(
        scatter_correctness.passed
        and speedup >= float(args.min_phase2_vs_full_speedup)
    )
    owner_promotion_candidate = bool(
        owner_correctness.passed
        and owner_speedup >= float(args.min_phase2_vs_full_speedup)
        and owner_vs_atomic_speedup > 1.0
    )
    return Row(
        tokens=tokens,
        active_experts=args.active_experts,
        max_rows_per_expert=max_rows,
        full_moe=full_moe,
        grouped_fc2_scatter=phase2,
        grouped_fc2_owner=phase2_owner,
        grouped_fc2_only=fc2_only,
        routed_scatter_only=scatter_only,
        routed_owner_only=owner_only,
        phase2_vs_full_speedup=speedup,
        owner_phase2_vs_full_speedup=owner_speedup,
        owner_phase2_vs_atomic_phase2_speedup=owner_vs_atomic_speedup,
        dense_plus_scatter_us=fc2_only.median_us + scatter_only.median_us,
        dense_plus_owner_us=fc2_only.median_us + owner_only.median_us,
        scatter_correctness=scatter_correctness,
        owner_correctness=owner_correctness,
        promotion_candidate=promotion_candidate,
        owner_promotion_candidate=owner_promotion_candidate,
        composed_export_owner=composed_owner,
        composed_vs_full_speedup=composed_speedup,
        composed_correctness=composed_correctness,
        composed_promotion_candidate=composed_promotion_candidate,
        static_export_debug=static_export_debug,
    )


def write_tsv(path: pathlib.Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = (
        "tokens",
        "active_experts",
        "max_rows_per_expert",
        "full_moe_median_us",
        "phase2_median_us",
        "owner_phase2_median_us",
        "fc2_only_median_us",
        "scatter_only_median_us",
        "owner_only_median_us",
        "dense_plus_scatter_us",
        "dense_plus_owner_us",
        "phase2_vs_full_speedup",
        "owner_phase2_vs_full_speedup",
        "owner_vs_atomic_phase2_speedup",
        "composed_export_owner_median_us",
        "composed_vs_full_speedup",
        "max_abs",
        "owner_max_abs",
        "composed_max_abs",
        "rmse",
        "owner_rmse",
        "composed_rmse",
        "cosine",
        "owner_cosine",
        "composed_cosine",
        "promotion_candidate",
        "owner_promotion_candidate",
        "composed_promotion_candidate",
    )
    lines = ["\t".join(headers)]
    for row in rows:
        lines.append(
            "\t".join(
                (
                    str(row.tokens),
                    str(row.active_experts),
                    str(row.max_rows_per_expert),
                    f"{row.full_moe.median_us:.3f}",
                    f"{row.grouped_fc2_scatter.median_us:.3f}",
                    f"{row.grouped_fc2_owner.median_us:.3f}",
                    f"{row.grouped_fc2_only.median_us:.3f}",
                    f"{row.routed_scatter_only.median_us:.3f}",
                    f"{row.routed_owner_only.median_us:.3f}",
                    f"{row.dense_plus_scatter_us:.3f}",
                    f"{row.dense_plus_owner_us:.3f}",
                    f"{row.phase2_vs_full_speedup:.6f}",
                    f"{row.owner_phase2_vs_full_speedup:.6f}",
                    f"{row.owner_phase2_vs_atomic_phase2_speedup:.6f}",
                    "" if row.composed_export_owner is None else f"{row.composed_export_owner.median_us:.3f}",
                    "" if row.composed_vs_full_speedup is None else f"{row.composed_vs_full_speedup:.6f}",
                    f"{row.scatter_correctness.max_abs:.8f}",
                    f"{row.owner_correctness.max_abs:.8f}",
                    "" if row.composed_correctness is None else f"{row.composed_correctness.max_abs:.8f}",
                    f"{row.scatter_correctness.rmse:.8f}",
                    f"{row.owner_correctness.rmse:.8f}",
                    "" if row.composed_correctness is None else f"{row.composed_correctness.rmse:.8f}",
                    f"{row.scatter_correctness.cosine:.10f}",
                    f"{row.owner_correctness.cosine:.10f}",
                    "" if row.composed_correctness is None else f"{row.composed_correctness.cosine:.10f}",
                    str(row.promotion_candidate),
                    str(row.owner_promotion_candidate),
                    str(row.composed_promotion_candidate),
                )
            )
        )
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[40, 48, 56, 64])
    parser.add_argument("--active-experts", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--activation-scale", type=float, default=0.5)
    parser.add_argument("--weight-scale", type=float, default=0.25)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--direct-max-m", type=int, default=8)
    parser.add_argument("--scatter-threads", type=int, default=256)
    parser.add_argument("--fc2-tile-mn", type=int, nargs=2, default=[64, 128])
    parser.add_argument("--max-abs-threshold", type=float, default=512.0)
    parser.add_argument("--min-phase2-vs-full-speedup", type=float, default=1.15)
    parser.add_argument("--include-static-export-composed", action="store_true")
    parser.add_argument("--debug-static-export-reference", action="store_true")
    parser.add_argument("--min-composed-vs-full-speedup", type=float, default=1.10)
    parser.add_argument("--flush-l2", action="store_true", dest="flush_l2", default=False)
    parser.add_argument("--no-flush-l2", action="store_false", dest="flush_l2")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--tsv-output", type=pathlib.Path, default=None)
    # Compatibility fields consumed by benchmark_dsv4_moe.make_case.
    parser.add_argument("--experts", type=int, default=DSV4_EXPERTS)
    parser.add_argument("--hidden", type=int, default=DSV4_HIDDEN)
    parser.add_argument("--intermediate-tp", type=int, default=DSV4_INTERMEDIATE_TP)
    parser.add_argument("--topk", type=int, default=DSV4_TOPK)
    parser.add_argument("--routing-pattern", default="active_pool")
    parser.add_argument("--routing-active-experts", type=int, default=16)
    parser.add_argument("--routing-tile-tokens", type=int, default=4)
    parser.add_argument("--routing-hash-stride", type=int, default=131)
    parser.add_argument("--routing-hash-delta", type=int, default=17)
    parser.add_argument("--block-scale", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=1.0)
    return parser.parse_args()


def print_row(row: Row) -> None:
    composed = ""
    if row.composed_export_owner is not None and row.composed_correctness is not None:
        composed = (
            f" composed={row.composed_export_owner.median_us:8.1f}us "
            f"composed_speedup={row.composed_vs_full_speedup:5.3f}x "
            f"composed_max_abs={row.composed_correctness.max_abs:.6f} "
            f"composed_cos={row.composed_correctness.cosine:.6f} "
            f"composed_promote={row.composed_promotion_candidate}"
        )
    print(
        f"M={row.tokens:>2} "
        f"full={row.full_moe.median_us:8.1f}us "
        f"phase2={row.grouped_fc2_scatter.median_us:8.1f}us "
        f"owner_phase2={row.grouped_fc2_owner.median_us:8.1f}us "
        f"fc2={row.grouped_fc2_only.median_us:8.1f}us "
        f"scatter={row.routed_scatter_only.median_us:8.1f}us "
        f"owner={row.routed_owner_only.median_us:8.1f}us "
        f"speedup={row.phase2_vs_full_speedup:5.3f}x "
        f"owner_speedup={row.owner_phase2_vs_full_speedup:5.3f}x "
        f"owner/atomic={row.owner_phase2_vs_atomic_phase2_speedup:5.3f}x "
        f"maxR={row.max_rows_per_expert:>2} "
        f"max_abs={row.scatter_correctness.max_abs:.6f} "
        f"owner_max_abs={row.owner_correctness.max_abs:.6f} "
        f"cos={row.scatter_correctness.cosine:.6f} "
        f"owner_cos={row.owner_correctness.cosine:.6f} "
        f"promote={row.promotion_candidate} "
        f"owner_promote={row.owner_promotion_candidate}"
        f"{composed}"
    )


def main() -> int:
    args = parse_args()
    if args.routing_active_experts != args.active_experts:
        args.routing_active_experts = args.active_experts
    device = require_sm120()
    torch.set_grad_enabled(False)
    l2_flush = make_l2_flush_fn(args.flush_l2, args.l2_flush_bytes)
    rows = [benchmark_shape(tokens, args=args, device=device, l2_flush=l2_flush) for tokens in args.batch_sizes]
    for row in rows:
        print_row(row)
    payload = {
        "benchmark": "dsv4_moe_fc2_grouped_dense_phase2_gate",
        "args": {
            key: str(value) if isinstance(value, pathlib.Path) else value
            for key, value in vars(args).items()
        },
        "notes": (
            "This measures grouped dense FP4 FC2 plus either one routed atomic "
            "scatter or a token-output-owned route reduction. It still writes "
            "the FC2 down_out tensor to global memory, so owner_phase2 is a "
            "stepping-stone gate for a fused FC2+route-reduce kernel rather "
            "than a production candidate by itself. It excludes FC1 activation "
            "materialization, so it must beat the full fused MoE incumbent by "
            "a large margin before any production split is justified. With "
            "--include-static-export-composed, it additionally times the "
            "benchmark-only static FC1+SiLU activation export followed by "
            "dense FC2 and owner reduction against the same full MoE case."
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
    composed_ok = (
        (not args.include_static_export_composed)
        or all(
            row.composed_correctness is not None and row.composed_correctness.passed
            for row in rows
        )
    )
    return 0 if all(row.scatter_correctness.passed for row in rows) and composed_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
