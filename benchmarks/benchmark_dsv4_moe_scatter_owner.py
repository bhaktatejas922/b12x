#!/usr/bin/env python3
"""Microbenchmark DSv4 MoE FC2 output reduction shapes.

This is a narrow cost model for the current static DSv4 MoE epilogue:

* current-like path: zero output, then 24 BF16 vector-atomic contributions
* owner path: one thread owns an output vector and writes the reduced value once

It intentionally does not model FC1/FC2 MMA. Use it only to decide whether the
24-way global atomic fan-in is large enough to justify a real output-owner MoE
kernel.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
from dataclasses import asdict, dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32
from cutlass.cute.runtime import from_dlpack

from benchmarks.common import bench_cuda_graph, capture_cuda_graph, make_l2_flush_fn, require_sm120
from b12x.cute.fp4 import get_ptr_as_int64, scatter_add_v4_bf16x2
from b12x.cute.utils import current_cuda_stream


def _to_cute_tensor(x: torch.Tensor, dtype) -> cute.Tensor:
    tensor = from_dlpack(x, assumed_align=16)
    tensor.element_type = dtype
    return tensor


@dataclass
class Timing:
    median_us: float
    min_us: float
    p90_us: float


@dataclass
class Row:
    tokens: int
    hidden: int
    contributions: int
    atomic: Timing
    owner: Timing
    speedup: float
    max_abs: float
    mean_abs: float
    cosine: float


def _summarize(values: list[float]) -> Timing:
    ordered = sorted(values)
    p90_idx = min(len(ordered) - 1, math.ceil(0.90 * len(ordered)) - 1)
    return Timing(
        median_us=statistics.median(ordered),
        min_us=ordered[0],
        p90_us=ordered[p90_idx],
    )


class AtomicScatterBench:
    def __init__(self, *, tokens: int, hidden: int, contributions: int, threads: int):
        if hidden % 8 != 0:
            raise ValueError("hidden must be divisible by 8")
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.contributions = int(contributions)
        self.threads = int(threads)
        self.vectors_per_row = hidden // 8
        self.total_vectors = contributions * tokens * self.vectors_per_row

    @cute.jit
    def __call__(
        self,
        partials: cute.Tensor,
        output: cute.Tensor,
        stream: cuda.CUstream,
    ):
        grid_x = cute.ceil_div(self.total_vectors, self.threads)
        self.kernel(partials, output).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, partials: cute.Tensor, output: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        idx = Int32(bidx) * Int32(self.threads) + Int32(tidx)
        stride = Int32(gdim_x) * Int32(self.threads)
        vectors_per_row = Int32(self.vectors_per_row)
        row_vectors = Int32(self.tokens * self.vectors_per_row)

        while idx < Int32(self.total_vectors):
            contribution = idx // row_vectors
            rem = idx - contribution * row_vectors
            token = rem // vectors_per_row
            vector_col = rem - token * vectors_per_row
            col = vector_col * Int32(8)

            v0 = cutlass.Float32(partials[contribution, token, col])
            v1 = cutlass.Float32(partials[contribution, token, col + Int32(1)])
            v2 = cutlass.Float32(partials[contribution, token, col + Int32(2)])
            v3 = cutlass.Float32(partials[contribution, token, col + Int32(3)])
            v4 = cutlass.Float32(partials[contribution, token, col + Int32(4)])
            v5 = cutlass.Float32(partials[contribution, token, col + Int32(5)])
            v6 = cutlass.Float32(partials[contribution, token, col + Int32(6)])
            v7 = cutlass.Float32(partials[contribution, token, col + Int32(7)])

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


class OutputOwnerBench:
    def __init__(self, *, tokens: int, hidden: int, contributions: int, threads: int):
        if hidden % 8 != 0:
            raise ValueError("hidden must be divisible by 8")
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.contributions = int(contributions)
        self.threads = int(threads)
        self.vectors_per_row = hidden // 8
        self.total_vectors = tokens * self.vectors_per_row

    @cute.jit
    def __call__(
        self,
        partials: cute.Tensor,
        output: cute.Tensor,
        stream: cuda.CUstream,
    ):
        grid_x = cute.ceil_div(self.total_vectors, self.threads)
        self.kernel(partials, output).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, partials: cute.Tensor, output: cute.Tensor):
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

            a0 = cutlass.Float32(0.0)
            a1 = cutlass.Float32(0.0)
            a2 = cutlass.Float32(0.0)
            a3 = cutlass.Float32(0.0)
            a4 = cutlass.Float32(0.0)
            a5 = cutlass.Float32(0.0)
            a6 = cutlass.Float32(0.0)
            a7 = cutlass.Float32(0.0)
            for contribution in cutlass.range_constexpr(self.contributions):
                a0 += cutlass.Float32(partials[contribution, token, col])
                a1 += cutlass.Float32(partials[contribution, token, col + Int32(1)])
                a2 += cutlass.Float32(partials[contribution, token, col + Int32(2)])
                a3 += cutlass.Float32(partials[contribution, token, col + Int32(3)])
                a4 += cutlass.Float32(partials[contribution, token, col + Int32(4)])
                a5 += cutlass.Float32(partials[contribution, token, col + Int32(5)])
                a6 += cutlass.Float32(partials[contribution, token, col + Int32(6)])
                a7 += cutlass.Float32(partials[contribution, token, col + Int32(7)])

            output[token, col] = a0.to(cutlass.BFloat16)
            output[token, col + Int32(1)] = a1.to(cutlass.BFloat16)
            output[token, col + Int32(2)] = a2.to(cutlass.BFloat16)
            output[token, col + Int32(3)] = a3.to(cutlass.BFloat16)
            output[token, col + Int32(4)] = a4.to(cutlass.BFloat16)
            output[token, col + Int32(5)] = a5.to(cutlass.BFloat16)
            output[token, col + Int32(6)] = a6.to(cutlass.BFloat16)
            output[token, col + Int32(7)] = a7.to(cutlass.BFloat16)
            idx += stride


def _compile(bench, partials: torch.Tensor, output: torch.Tensor):
    stream = current_cuda_stream()
    return cute.compile(
        bench,
        _to_cute_tensor(partials, cutlass.BFloat16),
        _to_cute_tensor(output, cutlass.BFloat16),
        stream,
    )


def _compare(reference: torch.Tensor, candidate: torch.Tensor) -> tuple[float, float, float]:
    ref = reference.float().reshape(-1)
    got = candidate.float().reshape(-1)
    diff = (ref - got).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cosine = float(torch.nn.functional.cosine_similarity(ref, got, dim=0).item())
    return max_abs, mean_abs, cosine


def _stream() -> cuda.CUstream:
    # torch.cuda.graph switches the active stream during capture.
    return current_cuda_stream()


def benchmark_shape(
    tokens: int,
    *,
    hidden: int,
    contributions: int,
    threads: int,
    warmup: int,
    iters: int,
    l2_flush,
) -> Row:
    torch.manual_seed(1234 + tokens)
    partials = (torch.randn((contributions, tokens, hidden), device="cuda") * 0.02).to(
        torch.bfloat16
    )
    atomic_out = torch.empty((tokens, hidden), device="cuda", dtype=torch.bfloat16)
    owner_out = torch.empty_like(atomic_out)
    reference = partials.float().sum(dim=0).to(torch.bfloat16)

    atomic = AtomicScatterBench(
        tokens=tokens,
        hidden=hidden,
        contributions=contributions,
        threads=threads,
    )
    owner = OutputOwnerBench(
        tokens=tokens,
        hidden=hidden,
        contributions=contributions,
        threads=threads,
    )
    atomic_compiled = _compile(atomic, partials, atomic_out)
    owner_compiled = _compile(owner, partials, owner_out)

    def run_atomic():
        atomic_out.zero_()
        atomic_compiled(
            _to_cute_tensor(partials, cutlass.BFloat16),
            _to_cute_tensor(atomic_out, cutlass.BFloat16),
            _stream(),
        )

    def run_owner():
        owner_compiled(
            _to_cute_tensor(partials, cutlass.BFloat16),
            _to_cute_tensor(owner_out, cutlass.BFloat16),
            _stream(),
        )

    run_atomic()
    run_owner()
    torch.cuda.synchronize()
    max_abs, mean_abs, cosine = _compare(reference, owner_out)

    atomic_graph = capture_cuda_graph(run_atomic, warmup=warmup)
    owner_graph = capture_cuda_graph(run_owner, warmup=warmup)
    atomic_stats = bench_cuda_graph(atomic_graph, replays=iters, l2_flush=l2_flush)
    owner_stats = bench_cuda_graph(owner_graph, replays=iters, l2_flush=l2_flush)

    atomic_timing = _summarize(atomic_stats["replay_us"])
    owner_timing = _summarize(owner_stats["replay_us"])
    return Row(
        tokens=tokens,
        hidden=hidden,
        contributions=contributions,
        atomic=atomic_timing,
        owner=owner_timing,
        speedup=atomic_timing.median_us / owner_timing.median_us,
        max_abs=max_abs,
        mean_abs=mean_abs,
        cosine=cosine,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[20, 24, 28, 40, 48, 56, 64])
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--contributions", type=int, default=24)
    parser.add_argument("--threads", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--no-flush-l2", action="store_true")
    parser.add_argument("--output", type=pathlib.Path, default=None)
    args = parser.parse_args()

    require_sm120()
    l2_flush = make_l2_flush_fn(not args.no_flush_l2)
    rows = [
        benchmark_shape(
            tokens,
            hidden=args.hidden,
            contributions=args.contributions,
            threads=args.threads,
            warmup=args.warmup,
            iters=args.iters,
            l2_flush=l2_flush,
        )
        for tokens in args.batch_sizes
    ]
    payload = {
        "benchmark": "dsv4_moe_scatter_atomic_vs_output_owner",
        "args": vars(args) | {"output": str(args.output) if args.output else None},
        "rows": [asdict(row) for row in rows],
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
