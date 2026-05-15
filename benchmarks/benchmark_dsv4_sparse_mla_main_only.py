#!/usr/bin/env python3
"""Paired microbenchmark for DSv4 sparse MLA decode.

The serving integration can conservatively route only the main sparse tier to
B12X while leaving extra-tier calls on the existing DeepSeek V4 sparse-decode
path.  This benchmark tests that exact candidate: live page-major cache shape,
topk=128, heads=64 by default, and no extra_k_cache.

It compares:
  1. current V1 path: deepseek_v4_kernel.ops.sparse_decode_fwd
  2. candidate path: b12x.cute.sm120.sparse_mla_decode_dsv4

Results are emitted as JSON and TSV so keep/revert decisions can be logged
without scraping stdout.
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

from b12x.attention.mla.reference_dsv4 import (  # noqa: E402
    _MLA_HEAD_DIM,
    pack_mla_kv_pages_reference,
    sparse_mla_reference,
)
from b12x.cute.sm120.sparse_mla_decode_dsv4 import (  # noqa: E402
    run_dsv4_sparse_mla_decode,
)


DSV4_V_REAL_DIM = 448
DSV4_V_HEAD_DIM = 512
MAIN_PAGE_BLOCK = 256
MAIN_PHYSICAL_STRIDE = 149760
EXTRA_TIER_SPECS = {
    "none": None,
    "cr4": {"page_block": 64, "physical_stride": 37440, "width": 512},
    "cr128": {"page_block": 2, "physical_stride": 1728, "width": 320},
}


def _parse_int_list(raw: str) -> list[int]:
    values: list[int] = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    if not values:
        raise ValueError("expected at least one integer")
    return values


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().reshape(-1),
        b.float().reshape(-1),
        dim=0,
    ).item()


def _with_page_padding(
    raw_pages: torch.Tensor,
    *,
    page_block: int,
    physical_stride: int,
) -> torch.Tensor:
    page_bytes = page_block * 584
    if raw_pages.ndim != 2 or raw_pages.shape[1] != page_bytes:
        raise ValueError(f"expected raw pages (*, {page_bytes}), got {tuple(raw_pages.shape)}")
    storage = torch.empty(
        (raw_pages.shape[0], physical_stride),
        dtype=torch.uint8,
        device=raw_pages.device,
    )
    useful = torch.as_strided(
        storage,
        size=(raw_pages.shape[0], page_bytes),
        stride=(physical_stride, 1),
    )
    useful.copy_(raw_pages.view(torch.uint8))
    return torch.as_strided(
        storage,
        size=(raw_pages.shape[0], page_block, 1, 584),
        stride=(physical_stride, 584, 584, 1),
    )


def _with_live_page_padding(
    raw_pages: torch.Tensor,
    *,
    page_block: int = MAIN_PAGE_BLOCK,
    physical_stride: int = MAIN_PHYSICAL_STRIDE,
) -> torch.Tensor:
    return _with_page_padding(
        raw_pages,
        page_block=page_block,
        physical_stride=physical_stride,
    )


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


def _make_case(
    *,
    rows: int,
    heads: int,
    width: int,
    pages: int,
    main_page_block: int = MAIN_PAGE_BLOCK,
    main_physical_stride: int = MAIN_PHYSICAL_STRIDE,
    q_scale: float = 0.06,
    k_nope_scale: float = 0.20,
    k_rope_scale: float = 0.04,
    extra_mode: str,
    extra_pages: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    tokens = max(pages * main_page_block, width)
    q = torch.randn(
        rows,
        1,
        heads,
        _MLA_HEAD_DIM,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    ) * q_scale
    k_nope = torch.randn(
        tokens,
        448,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    ) * k_nope_scale
    k_rope = torch.randn(
        tokens,
        64,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    ) * k_rope_scale
    cache = _with_live_page_padding(
        pack_mla_kv_pages_reference(k_nope, k_rope, page_block=main_page_block),
        page_block=main_page_block,
        physical_stride=main_physical_stride,
    )
    base = torch.arange(width, dtype=torch.int32, device=device)
    if tokens > width:
        offsets = (torch.arange(rows, dtype=torch.int32, device=device) * 17).unsqueeze(1)
        indices = (base.unsqueeze(0) + offsets) % tokens
    else:
        indices = base.unsqueeze(0).repeat(rows, 1)
    active = torch.full((rows,), width, dtype=torch.int32, device=device)
    sink = torch.linspace(-0.4, 0.3, heads, dtype=torch.float32, device=device)
    result = {
        "q": q,
        "cache": cache,
        "indices": indices.contiguous(),
        "active": active,
        "sink": sink,
    }
    spec = EXTRA_TIER_SPECS[extra_mode]
    if spec is None:
        return result

    extra_width = int(spec["width"])
    extra_page_block = int(spec["page_block"])
    extra_physical_stride = int(spec["physical_stride"])
    extra_tokens = max(extra_pages * extra_page_block, extra_width)
    extra_k_nope = torch.randn(
        extra_tokens,
        448,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    ) * 0.20
    extra_k_rope = torch.randn(
        extra_tokens,
        64,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    ) * 0.04
    extra_cache = _with_page_padding(
        pack_mla_kv_pages_reference(
            extra_k_nope,
            extra_k_rope,
            page_block=extra_page_block,
        ),
        page_block=extra_page_block,
        physical_stride=extra_physical_stride,
    )
    extra_base = torch.arange(extra_width, dtype=torch.int32, device=device)
    if extra_tokens > extra_width:
        extra_offsets = (
            torch.arange(rows, dtype=torch.int32, device=device) * 31
        ).unsqueeze(1)
        extra_indices = (extra_base.unsqueeze(0) + extra_offsets) % extra_tokens
    else:
        extra_indices = extra_base.unsqueeze(0).repeat(rows, 1)
    extra_active = torch.full((rows,), extra_width, dtype=torch.int32, device=device)
    result.update(
        {
            "extra_cache": extra_cache,
            "extra_indices": extra_indices.contiguous(),
            "extra_active": extra_active,
        }
    )
    return result


def _run_v1(
    *,
    q: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    active: torch.Tensor,
    sink: torch.Tensor | None,
    extra_cache: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    extra_active: torch.Tensor | None,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from deepseek_v4_kernel import ops as v1_ops

    out, lse, _, _ = v1_ops.sparse_decode_fwd(
        q,
        cache,
        indices.unsqueeze(1),
        active.unsqueeze(1),
        sink,
        None,
        None,
        extra_cache,
        None if extra_indices is None else extra_indices.unsqueeze(1),
        None if extra_active is None else extra_active.unsqueeze(1),
        DSV4_V_HEAD_DIM,
        sm_scale,
    )
    return out, lse


def _run_b12x(
    *,
    q: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    active: torch.Tensor,
    sink: torch.Tensor | None,
    extra_cache: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    extra_active: torch.Tensor | None,
    sm_scale: float,
    qk_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return run_dsv4_sparse_mla_decode(
        q=q,
        k_cache=cache,
        indices=indices,
        topk_length=active,
        attn_sink=sink,
        sm_scale=sm_scale,
        v_head_dim=DSV4_V_HEAD_DIM,
        extra_k_cache=extra_cache,
        extra_indices=extra_indices,
        extra_topk_length=extra_active,
        qk_bf16=qk_bf16,
    )


def _bench_case(
    *,
    rows: int,
    heads: int,
    width: int,
    pages: int,
    main_page_block: int,
    main_physical_stride: int,
    q_scale: float,
    k_nope_scale: float,
    k_rope_scale: float,
    extra_mode: str,
    extra_pages: int,
    warmup: int,
    iters: int,
    graph: bool,
    sink_enabled: bool,
    calls_per_graph: int,
    b12x_qk_bf16: bool,
    seed: int,
) -> dict[str, object]:
    case = _make_case(
        rows=rows,
        heads=heads,
        width=width,
        pages=pages,
        main_page_block=main_page_block,
        main_physical_stride=main_physical_stride,
        q_scale=q_scale,
        k_nope_scale=k_nope_scale,
        k_rope_scale=k_rope_scale,
        extra_mode=extra_mode,
        extra_pages=extra_pages,
        seed=seed,
    )
    q = case["q"]
    cache = case["cache"]
    indices = case["indices"]
    active = case["active"]
    sink = case["sink"] if sink_enabled else None
    extra_cache = case.get("extra_cache")
    extra_indices = case.get("extra_indices")
    extra_active = case.get("extra_active")
    sm_scale = _MLA_HEAD_DIM ** -0.5

    expected, expected_lse = sparse_mla_reference(
        q_all=q[:, 0],
        kv_cache=cache,
        page_table_1=indices,
        active_token_counts=active,
        extra_kv_cache=extra_cache,
        extra_page_table_1=extra_indices,
        extra_active_token_counts=extra_active,
        sm_scale=sm_scale,
        v_head_dim=DSV4_V_HEAD_DIM,
        attn_sink=sink,
        return_lse=True,
    )
    v1_out, v1_lse = _run_v1(
        q=q,
        cache=cache,
        indices=indices,
        active=active,
        sink=sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_active=extra_active,
        sm_scale=sm_scale,
    )
    b12x_out, b12x_lse = _run_b12x(
        q=q,
        cache=cache,
        indices=indices,
        active=active,
        sink=sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_active=extra_active,
        sm_scale=sm_scale,
        qk_bf16=b12x_qk_bf16,
    )
    torch.cuda.synchronize()

    v1_out_cos_real = _cosine(
        v1_out[..., :DSV4_V_REAL_DIM],
        expected.unsqueeze(1)[..., :DSV4_V_REAL_DIM],
    )
    b12x_out_cos_real = _cosine(
        b12x_out[..., :DSV4_V_REAL_DIM],
        expected.unsqueeze(1)[..., :DSV4_V_REAL_DIM],
    )
    v1_out_cos = _cosine(v1_out, expected.unsqueeze(1))
    b12x_out_cos = _cosine(b12x_out, expected.unsqueeze(1))
    v1_lse_max_abs = float((v1_lse[:, 0] - expected_lse).abs().max().item())
    b12x_lse_max_abs = float((b12x_lse[:, 0] - expected_lse).abs().max().item())
    b12x_vs_v1_cos_real = _cosine(
        b12x_out[..., :DSV4_V_REAL_DIM],
        v1_out[..., :DSV4_V_REAL_DIM],
    )
    b12x_vs_v1_cos = _cosine(b12x_out, v1_out)
    b12x_max_abs = float((b12x_out - expected.unsqueeze(1)).abs().max().item())
    b12x_vs_v1_max_abs = float((b12x_out - v1_out).abs().max().item())
    correct = (
        b12x_out_cos >= 0.999
        and b12x_vs_v1_cos >= 0.999
        and b12x_lse_max_abs <= 0.02
    )

    bench = _graph_bench if graph else _event_bench
    v1_timing = bench(
        lambda: _run_v1(
            q=q,
            cache=cache,
            indices=indices,
            active=active,
            sink=sink,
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
        lambda: _run_b12x(
            q=q,
            cache=cache,
            indices=indices,
            active=active,
            sink=sink,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            extra_active=extra_active,
            sm_scale=sm_scale,
            qk_bf16=b12x_qk_bf16,
        ),
        warmup=warmup,
        iters=iters,
        calls_per_iter=calls_per_graph,
    )
    speedup = v1_timing["median_us"] / b12x_timing["median_us"]
    return {
        "rows": rows,
        "heads": heads,
        "width": width,
        "pages": pages,
        "main_page_block": main_page_block,
        "main_physical_stride": main_physical_stride,
        "q_scale": q_scale,
        "k_nope_scale": k_nope_scale,
        "k_rope_scale": k_rope_scale,
        "extra_mode": extra_mode,
        "extra_pages": extra_pages if extra_mode != "none" else 0,
        "graph": graph,
        "sink": sink_enabled,
        "calls_per_graph": calls_per_graph,
        "b12x_qk_bf16": b12x_qk_bf16,
        "correct": correct,
        "v1": {
            **v1_timing,
            "out_cos_ref": v1_out_cos,
            "out_cos_ref_real": v1_out_cos_real,
            "lse_max_abs_ref": v1_lse_max_abs,
        },
        "b12x": {
            **b12x_timing,
            "out_cos_ref": b12x_out_cos,
            "out_cos_ref_real": b12x_out_cos_real,
            "out_cos_v1": b12x_vs_v1_cos,
            "out_cos_v1_real": b12x_vs_v1_cos_real,
            "lse_max_abs_ref": b12x_lse_max_abs,
            "max_abs_ref": b12x_max_abs,
            "max_abs_v1": b12x_vs_v1_max_abs,
        },
        "speedup_median": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="16,32,64")
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--pages", type=int, default=462)
    parser.add_argument(
        "--main-page-block",
        type=int,
        default=MAIN_PAGE_BLOCK,
        help="Logical main-tier tokens per page. Use 128 for DSv4 SWA and 256 for full pages.",
    )
    parser.add_argument(
        "--main-physical-stride",
        type=int,
        default=MAIN_PHYSICAL_STRIDE,
        help="Physical bytes per main-tier page. DSv4 SWA uses 74880; full pages use 149760.",
    )
    parser.add_argument("--q-scale", type=float, default=0.06)
    parser.add_argument("--k-nope-scale", type=float, default=0.20)
    parser.add_argument("--k-rope-scale", type=float, default=0.04)
    parser.add_argument(
        "--extra-modes",
        default="none",
        help="Comma-separated extra-tier modes to test: none,cr4,cr128.",
    )
    parser.add_argument("--extra-pages", type=int, default=4612)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument(
        "--sink-modes",
        default="on",
        help="Comma-separated sink modes to test: on,off. Default preserves the historical attn_sink path.",
    )
    parser.add_argument(
        "--calls-per-graph",
        type=int,
        default=1,
        help="Number of MLA calls captured/timed as one unit. Use >1 to model full-model graph node pressure.",
    )
    parser.add_argument(
        "--b12x-qk-bf16",
        action="store_true",
        help="Use B12X's accurate BF16-QK path instead of the default fast MXFP8-QK path.",
    )
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if torch.cuda.get_device_capability()[0] != 12:
        raise SystemExit(f"SM120 GPU required, got {torch.cuda.get_device_capability()}")

    os.environ.setdefault("B12X_MLA_DSV4_ENABLE_KERNEL", "1")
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
    sink_modes: list[bool] = []
    for item in args.sink_modes.replace(";", ",").split(","):
        mode = item.strip().lower()
        if not mode:
            continue
        if mode in ("on", "1", "true", "yes"):
            sink_modes.append(True)
        elif mode in ("off", "0", "false", "no"):
            sink_modes.append(False)
        else:
            raise ValueError(f"unknown sink mode {item!r}; expected on/off")
    sink_modes = list(dict.fromkeys(sink_modes))
    if not sink_modes:
        raise ValueError("--sink-modes must include at least one of on/off")
    if args.calls_per_graph <= 0:
        raise ValueError("--calls-per-graph must be positive")
    results = []
    for i, rows in enumerate(rows_list):
        for extra_idx, extra_mode in enumerate(extra_modes):
            for sink_enabled in sink_modes:
                seed_offset = i + extra_idx * 1000 + (10000 if not sink_enabled else 0)
                result = _bench_case(
                    rows=rows,
                    heads=args.heads,
                    width=args.width,
                    pages=args.pages,
                    main_page_block=args.main_page_block,
                    main_physical_stride=args.main_physical_stride,
                    q_scale=args.q_scale,
                    k_nope_scale=args.k_nope_scale,
                    k_rope_scale=args.k_rope_scale,
                    extra_mode=extra_mode,
                    extra_pages=args.extra_pages,
                    warmup=args.warmup,
                    iters=args.iters,
                    graph=args.graph,
                    sink_enabled=sink_enabled,
                    calls_per_graph=args.calls_per_graph,
                    b12x_qk_bf16=args.b12x_qk_bf16,
                    seed=args.seed + seed_offset,
                )
                results.append(result)
                print(
                    "RESULT "
                    f"rows={rows} heads={args.heads} width={args.width} "
                    f"main_page_block={args.main_page_block} "
                    f"main_stride={args.main_physical_stride} "
                    f"q_scale={args.q_scale:g} "
                    f"k_nope_scale={args.k_nope_scale:g} "
                    f"k_rope_scale={args.k_rope_scale:g} "
                    f"extra={extra_mode} sink={int(sink_enabled)} "
                    f"calls_per_graph={args.calls_per_graph} "
                    f"b12x_qk_bf16={int(args.b12x_qk_bf16)} "
                    f"v1_median_us={result['v1']['median_us']:.3f} "
                    f"b12x_median_us={result['b12x']['median_us']:.3f} "
                    f"speedup={result['speedup_median']:.3f} "
                    f"v1_capture_s={result['v1'].get('capture_wall_s', 0.0):.3f} "
                    f"b12x_capture_s={result['b12x'].get('capture_wall_s', 0.0):.3f} "
                    f"correct={result['correct']} "
                    f"b12x_cos_ref={result['b12x']['out_cos_ref']:.6f} "
                    f"b12x_cos_ref_real={result['b12x']['out_cos_ref_real']:.6f} "
                    f"b12x_lse_max_abs={result['b12x']['lse_max_abs_ref']:.6g}"
                )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "dsv4_sparse_mla",
        "gpu": torch.cuda.get_device_name(),
        "cuda_capability": list(torch.cuda.get_device_capability()),
        "env": {
            "B12X_MLA_DSV4_ENABLE_KERNEL": os.environ.get("B12X_MLA_DSV4_ENABLE_KERNEL"),
            "B12X_MLA_FORCE_REFERENCE": os.environ.get("B12X_MLA_FORCE_REFERENCE"),
            "DSV4_SPARSE_DECODE_HEADS_PER_CTA": os.environ.get("DSV4_SPARSE_DECODE_HEADS_PER_CTA"),
        },
        "calls_per_graph": args.calls_per_graph,
        "b12x_qk_bf16": args.b12x_qk_bf16,
        "main_page_block": args.main_page_block,
        "main_physical_stride": args.main_physical_stride,
        "q_scale": args.q_scale,
        "k_nope_scale": args.k_nope_scale,
        "k_rope_scale": args.k_rope_scale,
        "results": results,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    if args.output_tsv is not None:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w", encoding="utf-8") as handle:
            handle.write(
                "rows\theads\twidth\tmain_page_block\tmain_physical_stride\tq_scale\tk_nope_scale\tk_rope_scale\textra_mode\textra_pages\tgraph\tsink\tcalls_per_graph\t"
                "b12x_qk_bf16\tcorrect\tv1_median_us\tb12x_median_us\tspeedup_median\tv1_capture_wall_s\t"
                "b12x_capture_wall_s\tb12x_cos_ref\tb12x_cos_ref_real\t"
                "b12x_lse_max_abs_ref\tb12x_max_abs_ref\n"
            )
            for result in results:
                handle.write(
                    f"{result['rows']}\t{result['heads']}\t{result['width']}\t"
                    f"{result['main_page_block']}\t{result['main_physical_stride']}\t"
                    f"{result['q_scale']}\t{result['k_nope_scale']}\t{result['k_rope_scale']}\t"
                    f"{result['extra_mode']}\t{result['extra_pages']}\t"
                    f"{int(bool(result['graph']))}\t{int(bool(result['sink']))}\t"
                    f"{result['calls_per_graph']}\t{int(bool(result['b12x_qk_bf16']))}\t"
                    f"{int(bool(result['correct']))}\t"
                    f"{result['v1']['median_us']:.6f}\t"
                    f"{result['b12x']['median_us']:.6f}\t"
                    f"{result['speedup_median']:.6f}\t"
                    f"{result['v1'].get('capture_wall_s', 0.0):.6f}\t"
                    f"{result['b12x'].get('capture_wall_s', 0.0):.6f}\t"
                    f"{result['b12x']['out_cos_ref']:.9f}\t"
                    f"{result['b12x']['out_cos_ref_real']:.9f}\t"
                    f"{result['b12x']['lse_max_abs_ref']:.9f}\t"
                    f"{result['b12x']['max_abs_ref']:.9f}\n"
                )
    if not all(bool(result["correct"]) for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
