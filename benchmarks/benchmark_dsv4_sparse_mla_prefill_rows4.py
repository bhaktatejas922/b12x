#!/usr/bin/env python3
"""Paired microbenchmark for the DSv4 rows4 sparse-MLA prefill prototype.

This benchmark intentionally measures the graph-replayable kernel surface:
rows4 union metadata is built before timing, outputs are preallocated, and the
lower-level B12X launcher is called directly.  The high-level convenience API
allocates tensors and builds union tables, so it is not representative of a
production CUDA graph replay path.

The candidate does not fuse DSv4 attn_sink.  Use this as an upper-bound gate:
if the rows4 kernel cannot beat the native sparse path without sink overhead,
it is not worth a serving integration run.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


sys.path.insert(0, str(_repo_root()))

from benchmarks.benchmark_dsv4_sparse_mla_main_only import (  # noqa: E402
    DSV4_V_HEAD_DIM,
    EXTRA_TIER_SPECS,
    _cosine,
    _make_case,
    _parse_int_list,
    _run_v1,
)
from b12x.attention.mla.kernel_dsv4_prefill import (  # noqa: E402
    run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel,
    run_sparse_mla_prefill_rows4_heads16_union_kernel,
)
from b12x.attention.mla.prefill_union import (  # noqa: E402
    build_sparse_mla_prefill_rows4_union_tables_cuda,
    build_sparse_mla_prefill_rows4_union_tables_cuda_into,
)
from b12x.attention.mla.reference_dsv4 import (  # noqa: E402
    _MLA_HEAD_DIM,
    sparse_mla_reference,
)
from b12x.cute.sm120.sparse_mla_prefill_dsv4 import (  # noqa: E402
    _pad_rows4,
    _reshape_live_inputs,
    run_dsv4_sparse_mla_prefill_rows4_union,
    run_dsv4_sparse_mla_prefill_rows4_union_two_tier,
)


_LN2 = 0.6931471805599453


def _event_bench(
    fn: Callable[[], object],
    *,
    warmup: int,
    iters: int,
    calls_per_iter: int,
) -> dict[str, float]:
    for _ in range(warmup):
        for _ in range(calls_per_iter):
            fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        start.record()
        for _ in range(calls_per_iter):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end) * 1000.0) / float(calls_per_iter))
    return {
        "mean_us": float(statistics.mean(samples)),
        "median_us": float(statistics.median(samples)),
        "p90_us": float(
            statistics.quantiles(samples, n=10, method="inclusive")[8]
            if len(samples) >= 10
            else max(samples)
        ),
    }


def _graph_bench(
    fn: Callable[[], object],
    *,
    warmup: int,
    iters: int,
    calls_per_iter: int,
) -> dict[str, float]:
    for _ in range(warmup):
        for _ in range(calls_per_iter):
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    capture_started = time.perf_counter()
    with torch.cuda.graph(graph):
        for _ in range(calls_per_iter):
            fn()
    torch.cuda.synchronize()
    capture_wall_s = time.perf_counter() - capture_started
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    total_us = float(start.elapsed_time(end) * 1000.0)
    per_call_us = total_us / float(iters * calls_per_iter)
    return {
        "mean_us": per_call_us,
        "median_us": per_call_us,
        "p90_us": per_call_us,
        "graph_total_us": total_us / float(iters),
        "capture_wall_s": capture_wall_s,
    }


def _ceil_to_multiple(value: int, multiple: int) -> int:
    return ((int(value) + multiple - 1) // multiple) * multiple


def _run_rows4_candidate(
    *,
    q_all: torch.Tensor,
    cache: torch.Tensor,
    union_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    lse_log2: torch.Tensor,
    sm_scale: float,
    extra_cache: torch.Tensor | None,
    extra_union_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if extra_cache is None:
        run_sparse_mla_prefill_rows4_heads16_union_kernel(
            q_all=q_all,
            kv_cache=cache,
            union_indices=union_tables[0],
            union_masks=union_tables[1],
            union_counts=union_tables[2],
            sm_scale=sm_scale,
            output=output,
            lse_output=lse_log2,
        )
    else:
        if extra_union_tables is None:
            raise ValueError("extra_union_tables is required when extra_cache is set")
        run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
            q_all=q_all,
            kv_cache=cache,
            union_indices=union_tables[0],
            union_masks=union_tables[1],
            union_counts=union_tables[2],
            extra_kv_cache=extra_cache,
            extra_union_indices=extra_union_tables[0],
            extra_union_masks=extra_union_tables[1],
            extra_union_counts=extra_union_tables[2],
            sm_scale=sm_scale,
            output=output,
            lse_output=lse_log2,
        )
    return output, lse_log2 * _LN2


def _run_rows4_wrapper(
    *,
    q: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    active: torch.Tensor,
    sink: torch.Tensor | None,
    sm_scale: float,
    extra_cache: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    extra_active: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if extra_cache is None:
        return run_dsv4_sparse_mla_prefill_rows4_union(
            q=q,
            k_cache=cache,
            indices=indices,
            topk_length=active,
            attn_sink=sink,
            sm_scale=sm_scale,
            v_head_dim=DSV4_V_HEAD_DIM,
        )
    if extra_indices is None or extra_active is None:
        raise ValueError("extra indices and active lengths are required for two-tier wrapper")
    return run_dsv4_sparse_mla_prefill_rows4_union_two_tier(
        q=q,
        k_cache=cache,
        indices=indices,
        topk_length=active,
        extra_k_cache=extra_cache,
        extra_indices=extra_indices,
        extra_topk_length=extra_active,
        attn_sink=sink,
        sm_scale=sm_scale,
        v_head_dim=DSV4_V_HEAD_DIM,
    )


def _apply_attn_sink(
    output: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    sink_f32 = sink[: output.shape[1]].to(torch.float32).unsqueeze(0)
    sink_scale = torch.sigmoid(lse - sink_f32).to(output.dtype)
    output.mul_(sink_scale.unsqueeze(-1))
    return output, torch.logaddexp(lse, sink_f32)


def _apply_attn_sink_into(
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
    sink_f32: torch.Tensor,
    scratch: torch.Tensor,
    scale: torch.Tensor,
    scale_cast: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.sub(lse, sink_f32, out=scratch)
    torch.sigmoid(scratch, out=scale)
    scale_cast.copy_(scale)
    output.mul_(scale_cast.unsqueeze(-1))
    torch.logaddexp(lse, sink_f32, out=lse)
    return output, lse


def _bench_case(
    *,
    requested_rows: int,
    heads: int,
    width: int,
    pages: int,
    extra_mode: str,
    extra_pages: int,
    warmup: int,
    iters: int,
    graph: bool,
    calls_per_graph: int,
    include_wrapper: bool,
    include_wrapper_stages: bool,
    include_capture_safe_wrapper: bool,
    include_capture_safe_direct_q: bool,
    seed: int,
) -> dict[str, object]:
    rows = _ceil_to_multiple(requested_rows, 4)
    case = _make_case(
        rows=rows,
        heads=heads,
        width=width,
        pages=pages,
        extra_mode=extra_mode,
        extra_pages=extra_pages,
        seed=seed,
    )
    q = case["q"]
    q_all = q[:, 0]
    cache = case["cache"]
    indices = case["indices"]
    active = case["active"]
    extra_cache = case.get("extra_cache")
    extra_indices = case.get("extra_indices")
    extra_active = case.get("extra_active")
    sink = case["sink"]
    sm_scale = _MLA_HEAD_DIM ** -0.5
    if rows != requested_rows:
        active[requested_rows:] = 0
        if extra_active is not None:
            extra_active[requested_rows:] = 0

    union_tables = build_sparse_mla_prefill_rows4_union_tables_cuda(
        page_table_1=indices,
        active_token_counts=active,
    )
    extra_union_tables = None
    if extra_cache is not None:
        assert extra_indices is not None and extra_active is not None
        extra_union_tables = build_sparse_mla_prefill_rows4_union_tables_cuda(
            page_table_1=extra_indices,
            active_token_counts=extra_active,
        )
    output = torch.empty((rows, heads, DSV4_V_HEAD_DIM), dtype=torch.bfloat16, device=q.device)
    lse_log2 = torch.empty((rows, heads), dtype=torch.float32, device=q.device)

    expected, expected_lse = sparse_mla_reference(
        q_all=q_all,
        kv_cache=cache,
        page_table_1=indices,
        active_token_counts=active,
        extra_kv_cache=extra_cache,
        extra_page_table_1=extra_indices,
        extra_active_token_counts=extra_active,
        sm_scale=sm_scale,
        v_head_dim=DSV4_V_HEAD_DIM,
        attn_sink=None,
        return_lse=True,
    )
    v1_out, v1_lse = _run_v1(
        q=q,
        cache=cache,
        indices=indices,
        active=active,
        sink=None,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_active=extra_active,
        sm_scale=sm_scale,
    )
    b12x_out, b12x_lse = _run_rows4_candidate(
        q_all=q_all,
        cache=cache,
        union_tables=union_tables,
        output=output,
        lse_log2=lse_log2,
        sm_scale=sm_scale,
        extra_cache=extra_cache,
        extra_union_tables=extra_union_tables,
    )
    torch.cuda.synchronize()

    expected_v1 = expected.unsqueeze(1)
    b12x_v1 = b12x_out.unsqueeze(1)
    live = slice(0, requested_rows)
    b12x_out_cos = _cosine(b12x_out[live], expected[live])
    b12x_vs_v1_cos = _cosine(b12x_v1[live], v1_out[live])
    b12x_lse_max_abs = float((b12x_lse[live] - expected_lse[live]).abs().max().item())
    b12x_vs_v1_lse_max_abs = float(
        (b12x_lse[live] - v1_lse[live, 0]).abs().max().item()
    )
    b12x_max_abs_ref = float((b12x_out[live] - expected[live]).abs().max().item())
    v1_out_cos = _cosine(v1_out[live], expected_v1[live])
    v1_lse_max_abs = float((v1_lse[live, 0] - expected_lse[live]).abs().max().item())
    correct = (
        b12x_out_cos >= 0.999
        and b12x_vs_v1_cos >= 0.999
        and b12x_lse_max_abs <= 0.02
        and b12x_vs_v1_lse_max_abs <= 0.02
    )
    wrapper: dict[str, object] | None = None
    wrapper_stages: dict[str, object] | None = None
    capture_safe_wrapper: dict[str, object] | None = None
    capture_safe_direct_q: dict[str, object] | None = None
    if include_wrapper:
        live_q = q[:requested_rows]
        live_indices = indices[:requested_rows]
        live_active = active[:requested_rows]
        live_extra_indices = None if extra_indices is None else extra_indices[:requested_rows]
        live_extra_active = None if extra_active is None else extra_active[:requested_rows]
        wrapper_out, wrapper_lse = _run_rows4_wrapper(
            q=live_q,
            cache=cache,
            indices=live_indices,
            active=live_active,
            sink=sink,
            sm_scale=sm_scale,
            extra_cache=extra_cache,
            extra_indices=live_extra_indices,
            extra_active=live_extra_active,
        )
        torch.cuda.synchronize()
        wrapper_expected, wrapper_expected_lse = sparse_mla_reference(
            q_all=q_all[live],
            kv_cache=cache,
            page_table_1=indices[live],
            active_token_counts=active[live],
            extra_kv_cache=extra_cache,
            extra_page_table_1=None if extra_indices is None else extra_indices[live],
            extra_active_token_counts=None if extra_active is None else extra_active[live],
            sm_scale=sm_scale,
            v_head_dim=DSV4_V_HEAD_DIM,
            attn_sink=sink,
            return_lse=True,
        )
        wrapper_cos_ref = _cosine(wrapper_out[:, 0], wrapper_expected)
        wrapper_lse_max_abs = float(
            (wrapper_lse[:, 0] - wrapper_expected_lse).abs().max().item()
        )
        wrapper_timing = _event_bench(
            lambda: _run_rows4_wrapper(
                q=live_q,
                cache=cache,
                indices=live_indices,
                active=live_active,
                sink=sink,
                sm_scale=sm_scale,
                extra_cache=extra_cache,
                extra_indices=live_extra_indices,
                extra_active=live_extra_active,
            ),
            warmup=warmup,
            iters=iters,
            calls_per_iter=calls_per_graph,
        )
        wrapper = {
            **wrapper_timing,
            "graph": False,
            "sink": True,
            "out_cos_ref": wrapper_cos_ref,
            "lse_max_abs_ref": wrapper_lse_max_abs,
            "correct": wrapper_cos_ref >= 0.999 and wrapper_lse_max_abs <= 0.02,
        }
        if include_wrapper_stages:
            def _prepare_wrapper_inputs() -> tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
            ]:
                q_prepared, page_table, active_counts, live_rows = _reshape_live_inputs(
                    q=live_q,
                    indices=live_indices,
                    topk_length=live_active,
                )
                q_prepared, page_table, active_counts, live_rows = _pad_rows4(
                    q_all=q_prepared,
                    page_table_1=page_table,
                    active=active_counts,
                )
                extra_page_table = None
                extra_counts = None
                if live_extra_indices is not None and live_extra_active is not None:
                    extra_page_table = (
                        live_extra_indices.reshape(live_rows, -1)
                        .to(torch.int32)
                        .contiguous()
                    )
                    extra_counts = live_extra_active.reshape(-1).to(torch.int32).contiguous()
                    pad = int(q_prepared.shape[0]) - int(extra_page_table.shape[0])
                    if pad:
                        index_pad = torch.zeros(
                            (pad, extra_page_table.shape[1]),
                            dtype=extra_page_table.dtype,
                            device=extra_page_table.device,
                        )
                        active_pad = torch.zeros(
                            (pad,),
                            dtype=extra_counts.dtype,
                            device=extra_counts.device,
                        )
                        extra_page_table = torch.cat((extra_page_table, index_pad), dim=0)
                        extra_counts = torch.cat((extra_counts, active_pad), dim=0)
                return q_prepared, page_table, active_counts, extra_page_table, extra_counts

            def _build_prepared_tables() -> tuple[
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
            ]:
                _, page_table, active_counts, extra_page_table, extra_counts = (
                    _prepare_wrapper_inputs()
                )
                main_tables = build_sparse_mla_prefill_rows4_union_tables_cuda(
                    page_table_1=page_table,
                    active_token_counts=active_counts,
                )
                extra_tables = None
                if extra_page_table is not None and extra_counts is not None:
                    extra_tables = build_sparse_mla_prefill_rows4_union_tables_cuda(
                        page_table_1=extra_page_table,
                        active_token_counts=extra_counts,
                    )
                return main_tables, extra_tables

            def _run_prebuilt_with_sink() -> tuple[torch.Tensor, torch.Tensor]:
                prebuilt_out, prebuilt_lse = _run_rows4_candidate(
                    q_all=q_all,
                    cache=cache,
                    union_tables=union_tables,
                    output=output,
                    lse_log2=lse_log2,
                    sm_scale=sm_scale,
                    extra_cache=extra_cache,
                    extra_union_tables=extra_union_tables,
                )
                return _apply_attn_sink(prebuilt_out, prebuilt_lse, sink)

            stage_timings = {
                "reshape_pad": _event_bench(
                    _prepare_wrapper_inputs,
                    warmup=warmup,
                    iters=iters,
                    calls_per_iter=calls_per_graph,
                ),
                "reshape_pad_union_build": _event_bench(
                    _build_prepared_tables,
                    warmup=warmup,
                    iters=iters,
                    calls_per_iter=calls_per_graph,
                ),
                "prebuilt_kernel_plus_sink": _event_bench(
                    _run_prebuilt_with_sink,
                    warmup=warmup,
                    iters=iters,
                    calls_per_iter=calls_per_graph,
                ),
            }
            wrapper_stages = {
                "event_only": True,
                "note": (
                    "Stages are eager CUDA-event timings. reshape_pad_union_build "
                    "includes reshape/pad plus union table allocation/build."
                ),
                **stage_timings,
            }
        if include_capture_safe_wrapper:
            live_q_4d = live_q.contiguous()
            live_indices_2d = live_indices.reshape(requested_rows, -1).contiguous()
            live_active_1d = live_active.reshape(-1).contiguous()
            live_extra_indices_2d = (
                None
                if live_extra_indices is None
                else live_extra_indices.reshape(requested_rows, -1).contiguous()
            )
            live_extra_active_1d = (
                None
                if live_extra_active is None
                else live_extra_active.reshape(-1).contiguous()
            )

            q_ws = torch.zeros((rows, heads, DSV4_V_HEAD_DIM), dtype=q.dtype, device=q.device)
            page_ws = torch.zeros((rows, width), dtype=torch.int32, device=q.device)
            active_ws = torch.zeros((rows,), dtype=torch.int32, device=q.device)
            groups = rows // 4
            union_ws = (
                torch.empty((groups, 4 * width), dtype=torch.int32, device=q.device),
                torch.empty((groups, 4 * width), dtype=torch.int32, device=q.device),
                torch.empty((groups,), dtype=torch.int32, device=q.device),
            )
            extra_page_ws = None
            extra_active_ws = None
            extra_union_ws = None
            if extra_cache is not None:
                if live_extra_indices_2d is None or live_extra_active_1d is None:
                    raise ValueError("extra live tensors are required for capture-safe wrapper")
                extra_width = int(live_extra_indices_2d.shape[1])
                extra_page_ws = torch.zeros((rows, extra_width), dtype=torch.int32, device=q.device)
                extra_active_ws = torch.zeros((rows,), dtype=torch.int32, device=q.device)
                extra_union_ws = (
                    torch.empty((groups, 4 * extra_width), dtype=torch.int32, device=q.device),
                    torch.empty((groups, 4 * extra_width), dtype=torch.int32, device=q.device),
                    torch.empty((groups,), dtype=torch.int32, device=q.device),
                )
            capture_out = torch.empty((rows, heads, DSV4_V_HEAD_DIM), dtype=q.dtype, device=q.device)
            capture_lse_log2 = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
            capture_lse = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
            sink_scratch = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
            sink_scale = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
            sink_scale_cast = torch.empty((rows, heads), dtype=capture_out.dtype, device=q.device)
            sink_f32 = sink[:heads].to(torch.float32).reshape(1, heads).contiguous()

            def _copy_live_to_workspace() -> None:
                q_ws[:requested_rows].copy_(live_q_4d[:, 0])
                page_ws[:requested_rows].copy_(live_indices_2d)
                active_ws[:requested_rows].copy_(live_active_1d)
                if extra_page_ws is not None and extra_active_ws is not None:
                    assert live_extra_indices_2d is not None
                    assert live_extra_active_1d is not None
                    extra_page_ws[:requested_rows].copy_(live_extra_indices_2d)
                    extra_active_ws[:requested_rows].copy_(live_extra_active_1d)

            def _run_capture_safe_wrapper() -> tuple[torch.Tensor, torch.Tensor]:
                _copy_live_to_workspace()
                build_sparse_mla_prefill_rows4_union_tables_cuda_into(
                    page_table_1=page_ws,
                    active_token_counts=active_ws,
                    union_indices=union_ws[0],
                    union_masks=union_ws[1],
                    union_counts=union_ws[2],
                )
                if extra_cache is None:
                    run_sparse_mla_prefill_rows4_heads16_union_kernel(
                        q_all=q_ws,
                        kv_cache=cache,
                        union_indices=union_ws[0],
                        union_masks=union_ws[1],
                        union_counts=union_ws[2],
                        sm_scale=sm_scale,
                        output=capture_out,
                        lse_output=capture_lse_log2,
                    )
                else:
                    if extra_page_ws is None or extra_active_ws is None or extra_union_ws is None:
                        raise ValueError("extra workspaces are required")
                    build_sparse_mla_prefill_rows4_union_tables_cuda_into(
                        page_table_1=extra_page_ws,
                        active_token_counts=extra_active_ws,
                        union_indices=extra_union_ws[0],
                        union_masks=extra_union_ws[1],
                        union_counts=extra_union_ws[2],
                    )
                    run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
                        q_all=q_ws,
                        kv_cache=cache,
                        union_indices=union_ws[0],
                        union_masks=union_ws[1],
                        union_counts=union_ws[2],
                        extra_kv_cache=extra_cache,
                        extra_union_indices=extra_union_ws[0],
                        extra_union_masks=extra_union_ws[1],
                        extra_union_counts=extra_union_ws[2],
                        sm_scale=sm_scale,
                        output=capture_out,
                        lse_output=capture_lse_log2,
                    )
                torch.mul(capture_lse_log2, _LN2, out=capture_lse)
                return _apply_attn_sink_into(
                    output=capture_out,
                    lse=capture_lse,
                    sink_f32=sink_f32,
                    scratch=sink_scratch,
                    scale=sink_scale,
                    scale_cast=sink_scale_cast,
                )

            capture_out_check, capture_lse_check = _run_capture_safe_wrapper()
            torch.cuda.synchronize()
            capture_cos_ref = _cosine(capture_out_check[:requested_rows], wrapper_expected)
            capture_lse_max_abs = float(
                (capture_lse_check[:requested_rows] - wrapper_expected_lse).abs().max().item()
            )
            capture_timing = _graph_bench(
                _run_capture_safe_wrapper,
                warmup=warmup,
                iters=iters,
                calls_per_iter=calls_per_graph,
            )
            capture_safe_wrapper = {
                **capture_timing,
                "graph": True,
                "sink": True,
                "out_cos_ref": capture_cos_ref,
                "lse_max_abs_ref": capture_lse_max_abs,
                "correct": capture_cos_ref >= 0.999 and capture_lse_max_abs <= 0.02,
            }
        if include_capture_safe_direct_q:
            live_q_4d = live_q.contiguous()
            live_q_direct = live_q_4d[:, 0]
            live_indices_2d = live_indices.reshape(requested_rows, -1).contiguous()
            live_active_1d = live_active.reshape(-1).contiguous()
            live_extra_indices_2d = (
                None
                if live_extra_indices is None
                else live_extra_indices.reshape(requested_rows, -1).contiguous()
            )
            live_extra_active_1d = (
                None
                if live_extra_active is None
                else live_extra_active.reshape(-1).contiguous()
            )

            page_ws = torch.zeros((rows, width), dtype=torch.int32, device=q.device)
            active_ws = torch.zeros((rows,), dtype=torch.int32, device=q.device)
            groups = rows // 4
            union_ws = (
                torch.empty((groups, 4 * width), dtype=torch.int32, device=q.device),
                torch.empty((groups, 4 * width), dtype=torch.int32, device=q.device),
                torch.empty((groups,), dtype=torch.int32, device=q.device),
            )
            extra_page_ws = None
            extra_active_ws = None
            extra_union_ws = None
            if extra_cache is not None:
                if live_extra_indices_2d is None or live_extra_active_1d is None:
                    raise ValueError("extra live tensors are required for direct-q wrapper")
                extra_width = int(live_extra_indices_2d.shape[1])
                extra_page_ws = torch.zeros((rows, extra_width), dtype=torch.int32, device=q.device)
                extra_active_ws = torch.zeros((rows,), dtype=torch.int32, device=q.device)
                extra_union_ws = (
                    torch.empty((groups, 4 * extra_width), dtype=torch.int32, device=q.device),
                    torch.empty((groups, 4 * extra_width), dtype=torch.int32, device=q.device),
                    torch.empty((groups,), dtype=torch.int32, device=q.device),
                )
            direct_out = torch.empty((rows, heads, DSV4_V_HEAD_DIM), dtype=q.dtype, device=q.device)
            direct_lse_log2 = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
            direct_lse = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
            sink_scratch = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
            sink_scale = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
            sink_scale_cast = torch.empty((rows, heads), dtype=direct_out.dtype, device=q.device)
            sink_f32 = sink[:heads].to(torch.float32).reshape(1, heads).contiguous()

            def _copy_metadata_to_workspace() -> None:
                active_ws.zero_()
                page_ws[:requested_rows].copy_(live_indices_2d)
                active_ws[:requested_rows].copy_(live_active_1d)
                if extra_page_ws is not None and extra_active_ws is not None:
                    assert live_extra_indices_2d is not None
                    assert live_extra_active_1d is not None
                    extra_active_ws.zero_()
                    extra_page_ws[:requested_rows].copy_(live_extra_indices_2d)
                    extra_active_ws[:requested_rows].copy_(live_extra_active_1d)

            def _run_capture_safe_direct_q() -> tuple[torch.Tensor, torch.Tensor]:
                _copy_metadata_to_workspace()
                build_sparse_mla_prefill_rows4_union_tables_cuda_into(
                    page_table_1=page_ws,
                    active_token_counts=active_ws,
                    union_indices=union_ws[0],
                    union_masks=union_ws[1],
                    union_counts=union_ws[2],
                )
                if extra_cache is None:
                    run_sparse_mla_prefill_rows4_heads16_union_kernel(
                        q_all=live_q_direct,
                        kv_cache=cache,
                        union_indices=union_ws[0],
                        union_masks=union_ws[1],
                        union_counts=union_ws[2],
                        sm_scale=sm_scale,
                        output=direct_out,
                        lse_output=direct_lse_log2,
                    )
                else:
                    if extra_page_ws is None or extra_active_ws is None or extra_union_ws is None:
                        raise ValueError("extra workspaces are required")
                    build_sparse_mla_prefill_rows4_union_tables_cuda_into(
                        page_table_1=extra_page_ws,
                        active_token_counts=extra_active_ws,
                        union_indices=extra_union_ws[0],
                        union_masks=extra_union_ws[1],
                        union_counts=extra_union_ws[2],
                    )
                    run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
                        q_all=live_q_direct,
                        kv_cache=cache,
                        union_indices=union_ws[0],
                        union_masks=union_ws[1],
                        union_counts=union_ws[2],
                        extra_kv_cache=extra_cache,
                        extra_union_indices=extra_union_ws[0],
                        extra_union_masks=extra_union_ws[1],
                        extra_union_counts=extra_union_ws[2],
                        sm_scale=sm_scale,
                        output=direct_out,
                        lse_output=direct_lse_log2,
                    )
                torch.mul(direct_lse_log2, _LN2, out=direct_lse)
                return _apply_attn_sink_into(
                    output=direct_out,
                    lse=direct_lse,
                    sink_f32=sink_f32,
                    scratch=sink_scratch,
                    scale=sink_scale,
                    scale_cast=sink_scale_cast,
                )

            direct_out_check, direct_lse_check = _run_capture_safe_direct_q()
            torch.cuda.synchronize()
            direct_cos_ref = _cosine(direct_out_check[:requested_rows], wrapper_expected)
            direct_lse_max_abs = float(
                (direct_lse_check[:requested_rows] - wrapper_expected_lse).abs().max().item()
            )
            direct_timing = _graph_bench(
                _run_capture_safe_direct_q,
                warmup=warmup,
                iters=iters,
                calls_per_iter=calls_per_graph,
            )
            capture_safe_direct_q = {
                **direct_timing,
                "graph": True,
                "sink": True,
                "aligned_only": rows == requested_rows,
                "padded_rows": rows,
                "out_cos_ref": direct_cos_ref,
                "lse_max_abs_ref": direct_lse_max_abs,
                "correct": direct_cos_ref >= 0.999 and direct_lse_max_abs <= 0.02,
            }

    bench = _graph_bench if graph else _event_bench
    v1_timing = bench(
        lambda: _run_v1(
            q=q,
            cache=cache,
            indices=indices,
            active=active,
            sink=None,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            extra_active=extra_active,
            sm_scale=sm_scale,
        ),
        warmup=warmup,
        iters=iters,
        calls_per_iter=calls_per_graph,
    )
    b12x_timing = bench(
        lambda: _run_rows4_candidate(
            q_all=q_all,
            cache=cache,
            union_tables=union_tables,
            output=output,
            lse_log2=lse_log2,
            sm_scale=sm_scale,
            extra_cache=extra_cache,
            extra_union_tables=extra_union_tables,
        ),
        warmup=warmup,
        iters=iters,
        calls_per_iter=calls_per_graph,
    )
    if wrapper is not None:
        wrapper["speedup_vs_v1_graph_median"] = (
            v1_timing["median_us"] / wrapper["median_us"]
        )
    return {
        "requested_rows": requested_rows,
        "rows": rows,
        "heads": heads,
        "width": width,
        "pages": pages,
        "extra_mode": extra_mode,
        "extra_pages": extra_pages if extra_mode != "none" else 0,
        "graph": graph,
        "calls_per_graph": calls_per_graph,
        "sink": False,
        "correct": correct,
        "v1": {
            **v1_timing,
            "out_cos_ref": v1_out_cos,
            "lse_max_abs_ref": v1_lse_max_abs,
        },
        "b12x_rows4": {
            **b12x_timing,
            "out_cos_ref": b12x_out_cos,
            "out_cos_v1": b12x_vs_v1_cos,
            "lse_max_abs_ref": b12x_lse_max_abs,
            "lse_max_abs_v1": b12x_vs_v1_lse_max_abs,
            "max_abs_ref": b12x_max_abs_ref,
            "union_width": int(union_tables[0].shape[1]),
            "extra_union_width": 0
            if extra_union_tables is None
            else int(extra_union_tables[0].shape[1]),
            "max_union_count": int(union_tables[2].max().item()),
            "max_extra_union_count": 0
            if extra_union_tables is None
            else int(extra_union_tables[2].max().item()),
        },
        "speedup_median": v1_timing["median_us"] / b12x_timing["median_us"],
        "wrapper": wrapper,
        "wrapper_stages": wrapper_stages,
        "capture_safe_wrapper": capture_safe_wrapper,
        "capture_safe_direct_q": capture_safe_direct_q,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="1038,5460,6498,6740")
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--pages", type=int, default=462)
    parser.add_argument("--extra-modes", default="cr4")
    parser.add_argument("--extra-pages", type=int, default=4612)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--calls-per-graph", type=int, default=1)
    parser.add_argument(
        "--include-wrapper",
        action="store_true",
        help="Also time the allocating eager compatibility wrapper with attn_sink enabled.",
    )
    parser.add_argument(
        "--include-wrapper-stages",
        action="store_true",
        help="With --include-wrapper, time eager wrapper sub-stages for transfer-loss analysis.",
    )
    parser.add_argument(
        "--include-capture-safe-wrapper",
        action="store_true",
        help="With --include-wrapper, capture table build + rows4 kernel + sink using preallocated buffers.",
    )
    parser.add_argument(
        "--include-capture-safe-direct-q",
        action="store_true",
        help=(
            "With --include-wrapper, capture an aligned rows4 path that uses "
            "the live q[:,0] tensor directly instead of copying q into workspace."
        ),
    )
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if torch.cuda.get_device_capability()[0] != 12:
        raise SystemExit(f"SM120 GPU required, got {torch.cuda.get_device_capability()}")
    if args.heads <= 0 or args.heads > 64 or args.heads % 16 != 0:
        raise ValueError("--heads must be a positive multiple of 16 no larger than 64")
    if args.calls_per_graph <= 0:
        raise ValueError("--calls-per-graph must be positive")

    os.environ.setdefault("B12X_MLA_DSV4_PREFILL_ENABLE_KERNEL", "1")
    os.environ.setdefault("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")

    rows_list = _parse_int_list(args.rows)
    extra_modes: list[str] = []
    for item in args.extra_modes.replace(";", ",").split(","):
        mode = item.strip().lower()
        if not mode:
            continue
        if mode not in EXTRA_TIER_SPECS:
            raise ValueError(
                f"unknown extra mode {item!r}; expected one of {sorted(EXTRA_TIER_SPECS)}"
            )
        extra_modes.append(mode)
    extra_modes = list(dict.fromkeys(extra_modes))
    if not extra_modes:
        raise ValueError("--extra-modes must include at least one mode")

    results: list[dict[str, object]] = []
    for mode_idx, extra_mode in enumerate(extra_modes):
        for row_idx, rows in enumerate(rows_list):
            result = _bench_case(
                requested_rows=rows,
                heads=args.heads,
                width=args.width,
                pages=args.pages,
                extra_mode=extra_mode,
                extra_pages=args.extra_pages,
                warmup=args.warmup,
                iters=args.iters,
                graph=args.graph,
                calls_per_graph=args.calls_per_graph,
                include_wrapper=(
                    args.include_wrapper
                    or args.include_wrapper_stages
                    or args.include_capture_safe_wrapper
                    or args.include_capture_safe_direct_q
                ),
                include_wrapper_stages=args.include_wrapper_stages,
                include_capture_safe_wrapper=args.include_capture_safe_wrapper,
                include_capture_safe_direct_q=args.include_capture_safe_direct_q,
                seed=args.seed + row_idx + mode_idx * 1000,
            )
            results.append(result)
            wrapper = result.get("wrapper")
            wrapper_text = ""
            if isinstance(wrapper, dict):
                wrapper_text = (
                    f" wrapper={wrapper['median_us']:.3f}us "
                    f"wrapper_speedup={wrapper['speedup_vs_v1_graph_median']:.3f}x "
                    f"wrapper_correct={int(bool(wrapper['correct']))}"
                )
            print(
                f"rows={result['requested_rows']} padded={result['rows']} "
                f"extra={extra_mode} graph={int(args.graph)} "
                f"correct={int(bool(result['correct']))} "
                f"v1={result['v1']['median_us']:.3f}us "
                f"rows4={result['b12x_rows4']['median_us']:.3f}us "
                f"speedup={result['speedup_median']:.3f}x "
                f"union={result['b12x_rows4']['max_union_count']}/"
                f"{result['b12x_rows4']['max_extra_union_count']}"
                f"{wrapper_text}"
            )

    payload = {
        "benchmark": "dsv4_sparse_mla_prefill_rows4",
        "note": "candidate excludes attn_sink and prebuilds rows4 union metadata",
        "env": {
            "B12X_MLA_DSV4_PREFILL_ENABLE_KERNEL": os.environ.get(
                "B12X_MLA_DSV4_PREFILL_ENABLE_KERNEL"
            ),
            "B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION": os.environ.get(
                "B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION"
            ),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "include_wrapper": args.include_wrapper or args.include_wrapper_stages,
        "include_wrapper_stages": args.include_wrapper_stages,
        "include_capture_safe_wrapper": args.include_capture_safe_wrapper,
        "include_capture_safe_direct_q": args.include_capture_safe_direct_q,
        "results": results,
    }
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    if args.output_tsv:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w", encoding="utf-8") as f:
            f.write(
                "requested_rows\trows\textra_mode\tgraph\tcorrect\t"
                "v1_median_us\trows4_median_us\tspeedup_median\t"
                "v1_lse_max_abs_ref\trows4_lse_max_abs_ref\t"
                "rows4_lse_max_abs_v1\trows4_out_cos_ref\trows4_out_cos_v1\t"
                "union_width\textra_union_width\tmax_union_count\t"
                "max_extra_union_count\twrapper_median_us\t"
                "wrapper_speedup_vs_v1_graph_median\twrapper_correct\t"
                "wrapper_lse_max_abs_ref\twrapper_out_cos_ref\t"
                "stage_reshape_pad_median_us\t"
                "stage_reshape_pad_union_build_median_us\t"
                "stage_prebuilt_kernel_plus_sink_median_us\t"
                "capture_safe_wrapper_median_us\t"
                "capture_safe_wrapper_correct\t"
                "capture_safe_wrapper_lse_max_abs_ref\t"
                "capture_safe_wrapper_out_cos_ref\t"
                "capture_safe_direct_q_median_us\t"
                "capture_safe_direct_q_correct\t"
                "capture_safe_direct_q_lse_max_abs_ref\t"
                "capture_safe_direct_q_out_cos_ref\n"
            )
            for result in results:
                b12x = result["b12x_rows4"]
                v1 = result["v1"]
                wrapper = result.get("wrapper")
                wrapper_stages = result.get("wrapper_stages")
                capture_safe_wrapper = result.get("capture_safe_wrapper")
                capture_safe_direct_q = result.get("capture_safe_direct_q")
                if isinstance(wrapper, dict):
                    wrapper_median = f"{wrapper['median_us']:.6f}"
                    wrapper_speedup = f"{wrapper['speedup_vs_v1_graph_median']:.6f}"
                    wrapper_correct = str(int(bool(wrapper["correct"])))
                    wrapper_lse = f"{wrapper['lse_max_abs_ref']:.9f}"
                    wrapper_cos = f"{wrapper['out_cos_ref']:.9f}"
                else:
                    wrapper_median = ""
                    wrapper_speedup = ""
                    wrapper_correct = ""
                    wrapper_lse = ""
                    wrapper_cos = ""
                if isinstance(wrapper_stages, dict):
                    reshape_pad = wrapper_stages.get("reshape_pad", {})
                    union_build = wrapper_stages.get("reshape_pad_union_build", {})
                    kernel_sink = wrapper_stages.get("prebuilt_kernel_plus_sink", {})
                    stage_reshape_pad = f"{reshape_pad.get('median_us', 0.0):.6f}"
                    stage_union_build = f"{union_build.get('median_us', 0.0):.6f}"
                    stage_kernel_sink = f"{kernel_sink.get('median_us', 0.0):.6f}"
                else:
                    stage_reshape_pad = ""
                    stage_union_build = ""
                    stage_kernel_sink = ""
                if isinstance(capture_safe_wrapper, dict):
                    capture_safe_median = f"{capture_safe_wrapper['median_us']:.6f}"
                    capture_safe_correct = str(int(bool(capture_safe_wrapper["correct"])))
                    capture_safe_lse = f"{capture_safe_wrapper['lse_max_abs_ref']:.9f}"
                    capture_safe_cos = f"{capture_safe_wrapper['out_cos_ref']:.9f}"
                else:
                    capture_safe_median = ""
                    capture_safe_correct = ""
                    capture_safe_lse = ""
                    capture_safe_cos = ""
                if isinstance(capture_safe_direct_q, dict):
                    direct_q_median = f"{capture_safe_direct_q['median_us']:.6f}"
                    direct_q_correct = str(int(bool(capture_safe_direct_q["correct"])))
                    direct_q_lse = f"{capture_safe_direct_q['lse_max_abs_ref']:.9f}"
                    direct_q_cos = f"{capture_safe_direct_q['out_cos_ref']:.9f}"
                else:
                    direct_q_median = ""
                    direct_q_correct = ""
                    direct_q_lse = ""
                    direct_q_cos = ""
                f.write(
                    f"{result['requested_rows']}\t{result['rows']}\t"
                    f"{result['extra_mode']}\t{int(bool(result['graph']))}\t"
                    f"{int(bool(result['correct']))}\t"
                    f"{v1['median_us']:.6f}\t{b12x['median_us']:.6f}\t"
                    f"{result['speedup_median']:.6f}\t"
                    f"{v1['lse_max_abs_ref']:.9f}\t"
                    f"{b12x['lse_max_abs_ref']:.9f}\t"
                    f"{b12x['lse_max_abs_v1']:.9f}\t"
                    f"{b12x['out_cos_ref']:.9f}\t{b12x['out_cos_v1']:.9f}\t"
                    f"{b12x['union_width']}\t{b12x['extra_union_width']}\t"
                    f"{b12x['max_union_count']}\t{b12x['max_extra_union_count']}\t"
                    f"{wrapper_median}\t{wrapper_speedup}\t{wrapper_correct}\t"
                    f"{wrapper_lse}\t{wrapper_cos}\t"
                    f"{stage_reshape_pad}\t{stage_union_build}\t"
                    f"{stage_kernel_sink}\t"
                    f"{capture_safe_median}\t{capture_safe_correct}\t"
                    f"{capture_safe_lse}\t{capture_safe_cos}\t"
                    f"{direct_q_median}\t{direct_q_correct}\t"
                    f"{direct_q_lse}\t{direct_q_cos}\n"
                )


if __name__ == "__main__":
    main()
