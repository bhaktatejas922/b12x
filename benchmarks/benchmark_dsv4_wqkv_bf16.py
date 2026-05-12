#!/usr/bin/env python3
"""Paired BF16 wq_a + wkv projection benchmark for DSv4 Flash decode.

The live DSv4 Flash checkpoint keeps the attention prologue projections in
BF16. This benchmark compares the current two-GEMM contract against a
decode-friendly fused-weight variant that writes into preallocated output
buffers:

    split:  x[M,4096] @ wq_a[1024,4096].T and x @ wkv[512,4096].T
    split_parallel: split GEMMs issued like DSv4 graph-capture multi-stream
    fused:  x[M,4096] @ cat(wq_a, wkv)[1536,4096].T

It is intentionally a microbenchmark only. A serving integration must still
prove CUDA graph capture/replay stability before promotion.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
from typing import Callable

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"


@dataclass(frozen=True)
class Timing:
    median_us: float
    min_us: float
    p90_us: float


@dataclass(frozen=True)
class Correctness:
    max_abs: float
    mean_abs: float
    cosine: float
    passed: bool


@dataclass(frozen=True)
class Row:
    tokens: int
    split_alloc_us: Timing
    split_out_us: Timing
    split_parallel_us: Timing
    fused_alloc_us: Timing
    fused_out_us: Timing
    speedup_fused_out_vs_split_alloc: float
    speedup_fused_out_vs_split_out: float
    speedup_fused_out_vs_split_parallel: float
    correctness_q: Correctness
    correctness_kv: Correctness


def _parse_ints(text: str) -> list[int]:
    out: list[int] = []
    for raw in text.split(","):
        raw = raw.strip()
        if not raw:
            continue
        value = int(raw)
        if value <= 0:
            raise ValueError(f"expected positive integer, got {raw!r}")
        if value not in out:
            out.append(value)
    return out


def _quantile(values: list[float], q: float) -> float:
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (1.0 - (pos - lo)) + values[hi] * (pos - lo)


def _timing(values: list[float]) -> Timing:
    ordered = sorted(values)
    return Timing(
        median_us=float(statistics.median(ordered)),
        min_us=float(ordered[0]),
        p90_us=float(_quantile(ordered, 0.9)),
    )


def _time_graph(fn: Callable[[], object], *, warmup: int, iters: int, samples: int) -> Timing:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times: list[float] = []
    for _ in range(samples):
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / float(iters))
    return _timing(times)


def _correct(candidate: torch.Tensor, reference: torch.Tensor, *, max_abs_threshold: float) -> Correctness:
    cand = candidate.float()
    ref = reference.float()
    diff = (cand - ref).abs()
    cosine = F.cosine_similarity(cand.flatten(), ref.flatten(), dim=0).item()
    max_abs = diff.max().item()
    return Correctness(
        max_abs=float(max_abs),
        mean_abs=float(diff.mean().item()),
        cosine=float(cosine),
        passed=bool(cosine >= 0.9999 and max_abs <= max_abs_threshold),
    )


def run_case(tokens: int, args: argparse.Namespace) -> Row:
    torch.manual_seed(args.seed + tokens)
    device = torch.device("cuda")
    x = torch.randn((tokens, args.hidden), device=device, dtype=torch.bfloat16)
    wq = torch.randn((args.q_lora_rank, args.hidden), device=device, dtype=torch.bfloat16)
    wkv = torch.randn((args.kv_rank, args.hidden), device=device, dtype=torch.bfloat16)
    fused_w = torch.cat([wq, wkv], dim=0).contiguous()

    q_buf = torch.empty((tokens, args.q_lora_rank), device=device, dtype=torch.bfloat16)
    kv_buf = torch.empty((tokens, args.kv_rank), device=device, dtype=torch.bfloat16)
    fused_buf = torch.empty(
        (tokens, args.q_lora_rank + args.kv_rank),
        device=device,
        dtype=torch.bfloat16,
    )
    aux_stream = torch.cuda.Stream()
    current_stream = torch.cuda.current_stream()

    def split_alloc() -> tuple[torch.Tensor, torch.Tensor]:
        return F.linear(x, wq), F.linear(x, wkv)

    def split_out() -> tuple[torch.Tensor, torch.Tensor]:
        torch.mm(x, wq.t(), out=q_buf)
        torch.mm(x, wkv.t(), out=kv_buf)
        return q_buf, kv_buf

    def split_parallel() -> tuple[torch.Tensor, torch.Tensor]:
        aux_stream.wait_stream(current_stream)
        torch.mm(x, wq.t(), out=q_buf)
        with torch.cuda.stream(aux_stream):
            torch.mm(x, wkv.t(), out=kv_buf)
        current_stream.wait_stream(aux_stream)
        return q_buf, kv_buf

    def fused_alloc() -> torch.Tensor:
        return F.linear(x, fused_w)

    def fused_out() -> torch.Tensor:
        torch.mm(x, fused_w.t(), out=fused_buf)
        return fused_buf

    ref_q, ref_kv = split_alloc()
    fused = fused_out()
    q = fused[:, : args.q_lora_rank]
    kv = fused[:, args.q_lora_rank :]
    correctness_q = _correct(q, ref_q, max_abs_threshold=args.max_abs_threshold)
    correctness_kv = _correct(kv, ref_kv, max_abs_threshold=args.max_abs_threshold)

    split_alloc_us = _time_graph(
        split_alloc,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )
    split_out_us = _time_graph(
        split_out,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )
    split_parallel_us = _time_graph(
        split_parallel,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )
    fused_alloc_us = _time_graph(
        fused_alloc,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )
    fused_out_us = _time_graph(
        fused_out,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )

    return Row(
        tokens=tokens,
        split_alloc_us=split_alloc_us,
        split_out_us=split_out_us,
        split_parallel_us=split_parallel_us,
        fused_alloc_us=fused_alloc_us,
        fused_out_us=fused_out_us,
        speedup_fused_out_vs_split_alloc=split_alloc_us.median_us / fused_out_us.median_us,
        speedup_fused_out_vs_split_out=split_out_us.median_us / fused_out_us.median_us,
        speedup_fused_out_vs_split_parallel=split_parallel_us.median_us / fused_out_us.median_us,
        correctness_q=correctness_q,
        correctness_kv=correctness_kv,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="1,2,4,8,16,20,24,28,32,40,48,56,64")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--q-lora-rank", type=int, default=1024)
    parser.add_argument("--kv-rank", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--max-abs-threshold", type=float, default=0.0)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    rows = [run_case(tokens, args) for tokens in _parse_ints(args.tokens)]
    for row in rows:
        print(
            f"M={row.tokens:3d} split_alloc={row.split_alloc_us.median_us:8.3f}us "
            f"split_out={row.split_out_us.median_us:8.3f}us "
            f"split_parallel={row.split_parallel_us.median_us:8.3f}us "
            f"fused_out={row.fused_out_us.median_us:8.3f}us "
            f"speedup_serial={row.speedup_fused_out_vs_split_alloc:.3f}x "
            f"speedup_parallel={row.speedup_fused_out_vs_split_parallel:.3f}x "
            f"q_cos={row.correctness_q.cosine:.6f} kv_cos={row.correctness_kv.cosine:.6f}"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(
                {
                    "benchmark": "dsv4_wqkv_bf16",
                    "args": vars(args) | {
                        "output_json": str(args.output_json) if args.output_json else None,
                        "output_tsv": str(args.output_tsv) if args.output_tsv else None,
                    },
                    "rows": [asdict(row) for row in rows],
                },
                indent=2,
            )
            + "\n"
        )
    if args.output_tsv is not None:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w") as handle:
            handle.write(
                "tokens\tsplit_alloc_us\tsplit_out_us\tsplit_parallel_us\t"
                "fused_alloc_us\tfused_out_us\t"
                "speedup_fused_out_vs_split_alloc\tspeedup_fused_out_vs_split_out\t"
                "speedup_fused_out_vs_split_parallel\t"
                "q_max_abs\tq_cosine\tkv_max_abs\tkv_cosine\n"
            )
            for row in rows:
                handle.write(
                    f"{row.tokens}\t{row.split_alloc_us.median_us:.6f}\t"
                    f"{row.split_out_us.median_us:.6f}\t"
                    f"{row.split_parallel_us.median_us:.6f}\t"
                    f"{row.fused_alloc_us.median_us:.6f}\t"
                    f"{row.fused_out_us.median_us:.6f}\t"
                    f"{row.speedup_fused_out_vs_split_alloc:.6f}\t"
                    f"{row.speedup_fused_out_vs_split_out:.6f}\t"
                    f"{row.speedup_fused_out_vs_split_parallel:.6f}\t"
                    f"{row.correctness_q.max_abs:.8f}\t{row.correctness_q.cosine:.10f}\t"
                    f"{row.correctness_kv.max_abs:.8f}\t{row.correctness_kv.cosine:.10f}\n"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
