#!/usr/bin/env python3
"""Paired BF16 ``wo_a`` benchmark for DSv4 Flash decode.

The live DSv4 Flash attention epilogue keeps ``wo_a`` in BF16 unless the
separate FP8 experiment is enabled. SGLang currently computes:

    o = o.view(T, G, D)
    o = torch.einsum("tgd,grd->tgr", o, wo_a)
    o, _ = wo_b(o.flatten(1))

For TP4 DSv4 Flash, the local shape is ``G=2``, ``D=4096``, ``R=1024``. This
benchmark compares the current einsum layout against grouped ``bmm`` and two
direct flat-output GEMMs, with and without the following ``wo_b`` GEMM.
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
    einsum_flat_us: Timing
    bmm_flat_us: Timing
    serial_flat_us: Timing
    parallel_flat_us: Timing
    einsum_wob_us: Timing
    bmm_wob_us: Timing
    serial_wob_us: Timing
    parallel_wob_us: Timing
    serial_alloc_wob_us: Timing
    parallel_alloc_wob_us: Timing
    speedup_bmm_flat_vs_einsum: float
    speedup_serial_flat_vs_einsum: float
    speedup_parallel_flat_vs_einsum: float
    speedup_bmm_wob_vs_einsum: float
    speedup_serial_wob_vs_einsum: float
    speedup_parallel_wob_vs_einsum: float
    speedup_serial_alloc_wob_vs_einsum: float
    speedup_parallel_alloc_wob_vs_einsum: float
    correctness_bmm_flat: Correctness
    correctness_serial_flat: Correctness
    correctness_parallel_flat: Correctness
    correctness_bmm_wob: Correctness
    correctness_serial_wob: Correctness
    correctness_parallel_wob: Correctness
    correctness_serial_alloc_wob: Correctness
    correctness_parallel_alloc_wob: Correctness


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
    o = torch.randn((tokens, args.groups, args.group_dim), device=device, dtype=torch.bfloat16)
    wo_a = torch.randn((args.groups, args.rank, args.group_dim), device=device, dtype=torch.bfloat16)
    wo_b = torch.randn((args.hidden, args.groups * args.rank), device=device, dtype=torch.bfloat16)

    bmm_buf = torch.empty((args.groups, tokens, args.rank), device=device, dtype=torch.bfloat16)
    flat_buf = torch.empty((tokens, args.groups * args.rank), device=device, dtype=torch.bfloat16)
    final_buf = torch.empty((tokens, args.hidden), device=device, dtype=torch.bfloat16)
    aux_stream = torch.cuda.Stream()
    current_stream = torch.cuda.current_stream()

    def einsum_flat() -> torch.Tensor:
        return torch.einsum("tgd,grd->tgr", o, wo_a).flatten(1)

    def bmm_flat() -> torch.Tensor:
        torch.bmm(o.transpose(0, 1), wo_a.transpose(1, 2), out=bmm_buf)
        flat_buf.copy_(bmm_buf.transpose(0, 1).reshape(tokens, args.groups * args.rank))
        return flat_buf

    def serial_flat() -> torch.Tensor:
        for group in range(args.groups):
            start = group * args.rank
            stop = start + args.rank
            torch.mm(o[:, group, :], wo_a[group].t(), out=flat_buf[:, start:stop])
        return flat_buf

    def parallel_flat() -> torch.Tensor:
        if args.groups != 2:
            return serial_flat()
        aux_stream.wait_stream(current_stream)
        torch.mm(o[:, 0, :], wo_a[0].t(), out=flat_buf[:, : args.rank])
        with torch.cuda.stream(aux_stream):
            torch.mm(o[:, 1, :], wo_a[1].t(), out=flat_buf[:, args.rank : 2 * args.rank])
        current_stream.wait_stream(aux_stream)
        return flat_buf

    def einsum_wob() -> torch.Tensor:
        flat = einsum_flat()
        torch.mm(flat, wo_b.t(), out=final_buf)
        return final_buf

    def bmm_wob() -> torch.Tensor:
        flat = bmm_flat()
        torch.mm(flat, wo_b.t(), out=final_buf)
        return final_buf

    def serial_wob() -> torch.Tensor:
        flat = serial_flat()
        torch.mm(flat, wo_b.t(), out=final_buf)
        return final_buf

    def parallel_wob() -> torch.Tensor:
        flat = parallel_flat()
        torch.mm(flat, wo_b.t(), out=final_buf)
        return final_buf

    def serial_alloc_wob() -> torch.Tensor:
        flat = torch.empty(
            (tokens, args.groups * args.rank),
            device=device,
            dtype=torch.bfloat16,
        )
        for group in range(args.groups):
            start = group * args.rank
            stop = start + args.rank
            torch.mm(o[:, group, :], wo_a[group].t(), out=flat[:, start:stop])
        torch.mm(flat, wo_b.t(), out=final_buf)
        return final_buf

    def parallel_alloc_wob() -> torch.Tensor:
        if args.groups != 2:
            return serial_alloc_wob()
        flat = torch.empty(
            (tokens, args.groups * args.rank),
            device=device,
            dtype=torch.bfloat16,
        )
        aux_stream.wait_stream(current_stream)
        torch.mm(o[:, 0, :], wo_a[0].t(), out=flat[:, : args.rank])
        with torch.cuda.stream(aux_stream):
            torch.mm(o[:, 1, :], wo_a[1].t(), out=flat[:, args.rank : 2 * args.rank])
        current_stream.wait_stream(aux_stream)
        torch.mm(flat, wo_b.t(), out=final_buf)
        return final_buf

    ref_flat = einsum_flat().clone()
    ref_wob = einsum_wob().clone()

    correctness_bmm_flat = _correct(bmm_flat(), ref_flat, max_abs_threshold=args.max_abs_threshold)
    correctness_serial_flat = _correct(serial_flat(), ref_flat, max_abs_threshold=args.max_abs_threshold)
    correctness_parallel_flat = _correct(parallel_flat(), ref_flat, max_abs_threshold=args.max_abs_threshold)
    correctness_bmm_wob = _correct(bmm_wob(), ref_wob, max_abs_threshold=args.wob_max_abs_threshold)
    correctness_serial_wob = _correct(serial_wob(), ref_wob, max_abs_threshold=args.wob_max_abs_threshold)
    correctness_parallel_wob = _correct(parallel_wob(), ref_wob, max_abs_threshold=args.wob_max_abs_threshold)
    correctness_serial_alloc_wob = _correct(
        serial_alloc_wob(),
        ref_wob,
        max_abs_threshold=args.wob_max_abs_threshold,
    )
    correctness_parallel_alloc_wob = _correct(
        parallel_alloc_wob(),
        ref_wob,
        max_abs_threshold=args.wob_max_abs_threshold,
    )

    einsum_flat_us = _time_graph(einsum_flat, warmup=args.warmup, iters=args.iters, samples=args.samples)
    bmm_flat_us = _time_graph(bmm_flat, warmup=args.warmup, iters=args.iters, samples=args.samples)
    serial_flat_us = _time_graph(serial_flat, warmup=args.warmup, iters=args.iters, samples=args.samples)
    parallel_flat_us = _time_graph(parallel_flat, warmup=args.warmup, iters=args.iters, samples=args.samples)
    einsum_wob_us = _time_graph(einsum_wob, warmup=args.warmup, iters=args.iters, samples=args.samples)
    bmm_wob_us = _time_graph(bmm_wob, warmup=args.warmup, iters=args.iters, samples=args.samples)
    serial_wob_us = _time_graph(serial_wob, warmup=args.warmup, iters=args.iters, samples=args.samples)
    parallel_wob_us = _time_graph(parallel_wob, warmup=args.warmup, iters=args.iters, samples=args.samples)
    serial_alloc_wob_us = _time_graph(
        serial_alloc_wob,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )
    parallel_alloc_wob_us = _time_graph(
        parallel_alloc_wob,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )

    return Row(
        tokens=tokens,
        einsum_flat_us=einsum_flat_us,
        bmm_flat_us=bmm_flat_us,
        serial_flat_us=serial_flat_us,
        parallel_flat_us=parallel_flat_us,
        einsum_wob_us=einsum_wob_us,
        bmm_wob_us=bmm_wob_us,
        serial_wob_us=serial_wob_us,
        parallel_wob_us=parallel_wob_us,
        serial_alloc_wob_us=serial_alloc_wob_us,
        parallel_alloc_wob_us=parallel_alloc_wob_us,
        speedup_bmm_flat_vs_einsum=einsum_flat_us.median_us / bmm_flat_us.median_us,
        speedup_serial_flat_vs_einsum=einsum_flat_us.median_us / serial_flat_us.median_us,
        speedup_parallel_flat_vs_einsum=einsum_flat_us.median_us / parallel_flat_us.median_us,
        speedup_bmm_wob_vs_einsum=einsum_wob_us.median_us / bmm_wob_us.median_us,
        speedup_serial_wob_vs_einsum=einsum_wob_us.median_us / serial_wob_us.median_us,
        speedup_parallel_wob_vs_einsum=einsum_wob_us.median_us / parallel_wob_us.median_us,
        speedup_serial_alloc_wob_vs_einsum=einsum_wob_us.median_us / serial_alloc_wob_us.median_us,
        speedup_parallel_alloc_wob_vs_einsum=einsum_wob_us.median_us / parallel_alloc_wob_us.median_us,
        correctness_bmm_flat=correctness_bmm_flat,
        correctness_serial_flat=correctness_serial_flat,
        correctness_parallel_flat=correctness_parallel_flat,
        correctness_bmm_wob=correctness_bmm_wob,
        correctness_serial_wob=correctness_serial_wob,
        correctness_parallel_wob=correctness_parallel_wob,
        correctness_serial_alloc_wob=correctness_serial_alloc_wob,
        correctness_parallel_alloc_wob=correctness_parallel_alloc_wob,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="1,2,4,8,16,20,24,28,32,40,48,56,64")
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--group-dim", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--max-abs-threshold", type=float, default=2.0)
    parser.add_argument("--wob-max-abs-threshold", type=float, default=512.0)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.groups <= 0:
        raise ValueError("--groups must be positive")

    rows = [run_case(tokens, args) for tokens in _parse_ints(args.tokens)]
    for row in rows:
        print(
            f"M={row.tokens:3d} "
            f"woa_einsum={row.einsum_flat_us.median_us:8.3f}us "
            f"bmm={row.bmm_flat_us.median_us:8.3f}us "
            f"serial={row.serial_flat_us.median_us:8.3f}us "
            f"parallel={row.parallel_flat_us.median_us:8.3f}us "
            f"woab_einsum={row.einsum_wob_us.median_us:8.3f}us "
            f"woab_bmm={row.bmm_wob_us.median_us:8.3f}us "
            f"woab_serial={row.serial_wob_us.median_us:8.3f}us "
            f"woab_parallel={row.parallel_wob_us.median_us:8.3f}us "
            f"woab_parallel_alloc={row.parallel_alloc_wob_us.median_us:8.3f}us "
            f"sp_flat={row.speedup_parallel_flat_vs_einsum:.3f}x "
            f"sp_wob={row.speedup_parallel_wob_vs_einsum:.3f}x "
            f"sp_wob_alloc={row.speedup_parallel_alloc_wob_vs_einsum:.3f}x"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(
                {
                    "benchmark": "dsv4_woa_bf16",
                    "args": vars(args)
                    | {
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
                "tokens\teinsum_flat_us\tbmm_flat_us\tserial_flat_us\tparallel_flat_us\t"
                "einsum_wob_us\tbmm_wob_us\tserial_wob_us\tparallel_wob_us\t"
                "serial_alloc_wob_us\tparallel_alloc_wob_us\t"
                "speedup_bmm_flat_vs_einsum\tspeedup_serial_flat_vs_einsum\t"
                "speedup_parallel_flat_vs_einsum\tspeedup_bmm_wob_vs_einsum\t"
                "speedup_serial_wob_vs_einsum\tspeedup_parallel_wob_vs_einsum\t"
                "speedup_serial_alloc_wob_vs_einsum\t"
                "speedup_parallel_alloc_wob_vs_einsum\t"
                "bmm_flat_max_abs\tbmm_flat_cosine\tserial_flat_max_abs\tserial_flat_cosine\t"
                "parallel_flat_max_abs\tparallel_flat_cosine\tbmm_wob_max_abs\tbmm_wob_cosine\t"
                "serial_wob_max_abs\tserial_wob_cosine\tparallel_wob_max_abs\tparallel_wob_cosine\t"
                "serial_alloc_wob_max_abs\tserial_alloc_wob_cosine\t"
                "parallel_alloc_wob_max_abs\tparallel_alloc_wob_cosine\n"
            )
            for row in rows:
                handle.write(
                    f"{row.tokens}\t{row.einsum_flat_us.median_us:.6f}\t"
                    f"{row.bmm_flat_us.median_us:.6f}\t{row.serial_flat_us.median_us:.6f}\t"
                    f"{row.parallel_flat_us.median_us:.6f}\t{row.einsum_wob_us.median_us:.6f}\t"
                    f"{row.bmm_wob_us.median_us:.6f}\t{row.serial_wob_us.median_us:.6f}\t"
                    f"{row.parallel_wob_us.median_us:.6f}\t"
                    f"{row.serial_alloc_wob_us.median_us:.6f}\t"
                    f"{row.parallel_alloc_wob_us.median_us:.6f}\t"
                    f"{row.speedup_bmm_flat_vs_einsum:.6f}\t"
                    f"{row.speedup_serial_flat_vs_einsum:.6f}\t"
                    f"{row.speedup_parallel_flat_vs_einsum:.6f}\t"
                    f"{row.speedup_bmm_wob_vs_einsum:.6f}\t"
                    f"{row.speedup_serial_wob_vs_einsum:.6f}\t"
                    f"{row.speedup_parallel_wob_vs_einsum:.6f}\t"
                    f"{row.speedup_serial_alloc_wob_vs_einsum:.6f}\t"
                    f"{row.speedup_parallel_alloc_wob_vs_einsum:.6f}\t"
                    f"{row.correctness_bmm_flat.max_abs:.8f}\t{row.correctness_bmm_flat.cosine:.10f}\t"
                    f"{row.correctness_serial_flat.max_abs:.8f}\t{row.correctness_serial_flat.cosine:.10f}\t"
                    f"{row.correctness_parallel_flat.max_abs:.8f}\t{row.correctness_parallel_flat.cosine:.10f}\t"
                    f"{row.correctness_bmm_wob.max_abs:.8f}\t{row.correctness_bmm_wob.cosine:.10f}\t"
                    f"{row.correctness_serial_wob.max_abs:.8f}\t{row.correctness_serial_wob.cosine:.10f}\t"
                    f"{row.correctness_parallel_wob.max_abs:.8f}\t"
                    f"{row.correctness_parallel_wob.cosine:.10f}\t"
                    f"{row.correctness_serial_alloc_wob.max_abs:.8f}\t"
                    f"{row.correctness_serial_alloc_wob.cosine:.10f}\t"
                    f"{row.correctness_parallel_alloc_wob.max_abs:.8f}\t"
                    f"{row.correctness_parallel_alloc_wob.cosine:.10f}\n"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
