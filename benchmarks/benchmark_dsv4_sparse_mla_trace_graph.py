#!/usr/bin/env python3
"""Replay a DSv4 sparse-MLA serving trace as one CUDA graph.

This is a crash/isolation harness for the serving path.  The paired MLA
microbench times one shape and one extra tier at a time; SGLang captures a
mixed graph containing main, C4, and C128 calls for every CUDA graph batch
shape.  This script replays that traced hit sequence in one process so graph
replay failures can be debugged before another full server run.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


sys.path.insert(0, str(_repo_root()))

from benchmarks.benchmark_dsv4_sparse_mla_main_only import (  # noqa: E402
    DSV4_V_REAL_DIM,
    _MLA_HEAD_DIM,
    _cosine,
    _make_case,
    _run_b12x,
    _run_v1,
)


SequenceItem = tuple[int, str]


def _trace_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(path.glob("*.jsonl"))


def _mode_name(compress_ratio: int) -> str:
    if compress_ratio == 0:
        return "none"
    if compress_ratio == 4:
        return "cr4"
    if compress_ratio == 128:
        return "cr128"
    raise ValueError(f"unsupported {compress_ratio=}")


def _load_sequence(
    path: Path,
    *,
    capturing_only: bool,
    include_compress_ratio_rejects: bool,
) -> list[SequenceItem]:
    files = _trace_files(path)
    if not files:
        raise FileNotFoundError(f"no JSONL trace files under {path}")
    sequence: list[SequenceItem] = []
    allowed_reasons = {"hit"}
    if include_compress_ratio_rejects:
        allowed_reasons.add("reject_compress_ratio")
    with files[0].open() as handle:
        for line_no, line in enumerate(handle, start=1):
            event = json.loads(line)
            if event.get("reason") not in allowed_reasons:
                continue
            if capturing_only and not bool(event.get("capturing", False)):
                continue
            q_shape = event.get("q_shape") or []
            if not q_shape:
                raise ValueError(f"{files[0]}:{line_no}: missing q_shape")
            sequence.append((int(q_shape[0]), _mode_name(int(event["compress_ratio"]))))
    if not sequence:
        raise ValueError(f"no hit events found in {files[0]}")
    return sequence


def _call_backend(
    case: dict[str, torch.Tensor],
    *,
    sm_scale: float,
    backend: str,
    qk_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if backend == "b12x":
        return _run_b12x(
            q=case["q"],
            cache=case["cache"],
            indices=case["indices"],
            active=case["active"],
            sink=case["sink"],
            extra_cache=case.get("extra_cache"),
            extra_indices=case.get("extra_indices"),
            extra_active=case.get("extra_active"),
            sm_scale=sm_scale,
            qk_bf16=qk_bf16,
        )
    return _run_v1(
        q=case["q"],
        cache=case["cache"],
        indices=case["indices"],
        active=case["active"],
        sink=case["sink"],
        extra_cache=case.get("extra_cache"),
        extra_indices=case.get("extra_indices"),
        extra_active=case.get("extra_active"),
        sm_scale=sm_scale,
    )


def _check_case(
    case: dict[str, torch.Tensor],
    *,
    sm_scale: float,
    qk_bf16: bool,
) -> dict[str, float]:
    v1_out, v1_lse = _run_v1(
        q=case["q"],
        cache=case["cache"],
        indices=case["indices"],
        active=case["active"],
        sink=case["sink"],
        extra_cache=case.get("extra_cache"),
        extra_indices=case.get("extra_indices"),
        extra_active=case.get("extra_active"),
        sm_scale=sm_scale,
    )
    b12x_out, b12x_lse = _call_backend(
        case,
        sm_scale=sm_scale,
        backend="b12x",
        qk_bf16=qk_bf16,
    )
    torch.cuda.synchronize()
    return {
        "out_cos_v1": _cosine(
            b12x_out[..., :DSV4_V_REAL_DIM],
            v1_out[..., :DSV4_V_REAL_DIM],
        ),
        "lse_max_abs_v1": float((b12x_lse - v1_lse).abs().max().item()),
    }


def _run_sequence(
    sequence: list[SequenceItem],
    cases: dict[SequenceItem, dict[str, torch.Tensor]],
    *,
    sm_scale: float,
    start_index: int,
    max_calls: int | None,
    backend: str,
    qk_bf16: bool,
) -> None:
    selected = sequence[start_index:]
    if max_calls is not None:
        selected = selected[:max_calls]
    for offset, item in enumerate(selected):
        try:
            _call_backend(
                cases[item],
                sm_scale=sm_scale,
                backend=backend,
                qk_bf16=qk_bf16,
            )
        except Exception as exc:
            call_index = start_index + offset
            raise RuntimeError(
                f"trace graph call failed for {backend} at index={call_index} item={item}"
            ) from exc


def _stats(samples: list[float]) -> dict[str, float]:
    return {
        "mean_us": float(statistics.mean(samples)),
        "median_us": float(statistics.median(samples)),
        "p90_us": float(
            statistics.quantiles(samples, n=10, method="inclusive")[8]
            if len(samples) >= 10
            else max(samples)
        ),
    }


def _measure_backend(
    *,
    backend: str,
    sequence: list[SequenceItem],
    selected_sequence: list[SequenceItem],
    cases: dict[SequenceItem, dict[str, torch.Tensor]],
    sm_scale: float,
    start_index: int,
    max_calls: int | None,
    warmup: int,
    iters: int,
    qk_bf16: bool,
) -> dict[str, Any]:
    for _ in range(warmup):
        _run_sequence(
            sequence,
            cases,
            sm_scale=sm_scale,
            start_index=start_index,
            max_calls=max_calls,
            backend=backend,
            qk_bf16=qk_bf16,
        )
    torch.cuda.synchronize()
    print(f"completed {backend} eager warmup", file=sys.stderr, flush=True)

    graph = torch.cuda.CUDAGraph()
    capture_started = time.perf_counter()
    with torch.cuda.graph(graph):
        _run_sequence(
            sequence,
            cases,
            sm_scale=sm_scale,
            start_index=start_index,
            max_calls=max_calls,
            backend=backend,
            qk_bf16=qk_bf16,
        )
    torch.cuda.synchronize()
    capture_wall_s = time.perf_counter() - capture_started
    print(
        f"captured {backend} graph capture_wall_s={capture_wall_s:.3f}",
        file=sys.stderr,
        flush=True,
    )

    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    print(f"completed {backend} graph warmup replay", file=sys.stderr, flush=True)

    samples: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end) * 1000.0))

    return {
        "capture_wall_s": capture_wall_s,
        "graph_total": _stats(samples),
        "per_call_median_us": float(statistics.median(samples) / len(selected_sequence)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_path", type=Path)
    parser.add_argument("--pages", type=int, default=508)
    parser.add_argument("--extra-pages", type=int, default=5074)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--all-hits", action="store_true")
    parser.add_argument(
        "--include-compress-ratio-rejects",
        action="store_true",
        help=(
            "Replay TARGET_VERIFY reject_compress_ratio records as V1 sparse "
            "decode CR4/CR128 calls. This models production sparse-decode "
            "traffic better than the B12X hit-only trace."
        ),
    )
    parser.add_argument("--check-correctness", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--backend", choices=("b12x", "v1", "both"), default="b12x")
    parser.add_argument(
        "--b12x-qk-bf16",
        action="store_true",
        help="Use BF16 QK in the B12X sparse MLA path, matching serving when that route is enabled.",
    )
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    sequence = _load_sequence(
        args.trace_path,
        capturing_only=not args.all_hits,
        include_compress_ratio_rejects=args.include_compress_ratio_rejects,
    )
    selected_sequence = sequence[args.start_index :]
    if args.max_calls is not None:
        selected_sequence = selected_sequence[: args.max_calls]
    if not selected_sequence:
        raise ValueError("selected trace slice is empty")
    unique_items = sorted(set(selected_sequence), key=lambda item: (-item[0], item[1]))
    mode_counts = {
        mode: sum(1 for _, item_mode in selected_sequence if item_mode == mode)
        for mode in sorted({mode for _, mode in selected_sequence})
    }
    print(
        "loaded "
        f"sequence_len={len(sequence)} selected_len={len(selected_sequence)} "
        f"unique_cases={len(unique_items)} mode_counts={mode_counts}",
        file=sys.stderr,
        flush=True,
    )
    sm_scale = _MLA_HEAD_DIM ** -0.5
    cases = {
        item: _make_case(
            rows=item[0],
            heads=args.heads,
            width=128,
            pages=args.pages,
            extra_mode=item[1],
            extra_pages=args.extra_pages,
            seed=args.seed + i,
        )
        for i, item in enumerate(unique_items)
    }
    print("built cases", file=sys.stderr, flush=True)

    correctness: dict[str, dict[str, float]] = {}
    if args.check_correctness:
        for item, case in cases.items():
            check = _check_case(
                case,
                sm_scale=sm_scale,
                qk_bf16=args.b12x_qk_bf16,
            )
            correctness[f"{item[0]}:{item[1]}"] = check
            if check["out_cos_v1"] < 0.999 or check["lse_max_abs_v1"] > 0.03:
                raise AssertionError(f"correctness failed for {item}: {check}")
        print("checked correctness", file=sys.stderr, flush=True)

    backends = ["b12x", "v1"] if args.backend == "both" else [args.backend]
    backend_results = {
        backend: _measure_backend(
            backend=backend,
            sequence=sequence,
            selected_sequence=selected_sequence,
            cases=cases,
            sm_scale=sm_scale,
            start_index=args.start_index,
            max_calls=args.max_calls,
            warmup=args.warmup,
            iters=args.iters,
            qk_bf16=args.b12x_qk_bf16,
        )
        for backend in backends
    }

    result: dict[str, Any] = {
        "trace_path": str(args.trace_path),
        "backend": args.backend,
        "b12x_qk_bf16": args.b12x_qk_bf16,
        "capturing_only": not args.all_hits,
        "include_compress_ratio_rejects": args.include_compress_ratio_rejects,
        "sequence_len": len(sequence),
        "selected_len": len(selected_sequence),
        "start_index": args.start_index,
        "max_calls": args.max_calls,
        "selected_mode_counts": mode_counts,
        "unique_cases": [f"{rows}:{mode}" for rows, mode in unique_items],
        "backend_results": backend_results,
        "correctness": correctness,
    }
    if len(backends) == 1:
        only = backend_results[backends[0]]
        result.update(only)
    elif {"b12x", "v1"} <= set(backend_results):
        b12x_median = backend_results["b12x"]["graph_total"]["median_us"]
        v1_median = backend_results["v1"]["graph_total"]["median_us"]
        result["b12x_speedup_vs_v1"] = float(v1_median / b12x_median)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output_json:
        args.output_json.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
