#!/usr/bin/env python3
"""Paired BF16 ``wq_b -> q_out`` benchmark for DSv4 Flash decode.

The live TP4 path computes local query heads with:

    q, _ = wq_b(q_lora)          # [T, 8192], contiguous
    q = q.view(T, 16, 512)
    rms_normalize_triton(q)
    q_out.copy_(q)               # q_out is a TP slice of [T, 64, 512]

This benchmark tests whether writing the GEMM directly into the padded TP
slice and running a strided RMSNorm there is still faster once the missing norm
cost is included. It intentionally does not include RoPE; both paths still need
RoPE, and this isolates the copy/rematerialization decision.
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
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]


@triton.jit
def _rms_norm_rows_kernel(
    x_ptr,
    eps: tl.constexpr,
    token_stride: tl.constexpr,
    local_heads: tl.constexpr,
    dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // local_heads
    head = row - token * local_heads
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim
    base = token * token_stride + head * dim
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / dim
    scale = tl.rsqrt(mean_sq + eps)
    tl.store(x_ptr + base + offs, x * scale, mask=mask)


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
    baseline_mm_copy_us: Timing
    candidate_strided_us: Timing
    speedup: float
    correctness: Correctness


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


def _rms_norm_rows(
    x: torch.Tensor,
    *,
    rows: int,
    token_stride: int,
    local_heads: int,
    head_dim: int,
    eps: float,
) -> torch.Tensor:
    _rms_norm_rows_kernel[(rows,)](
        x,
        eps,
        token_stride,
        local_heads,
        head_dim,
        BLOCK_SIZE=triton.next_power_of_2(head_dim),
        num_warps=8,
    )
    return x


def _correct(candidate: torch.Tensor, reference: torch.Tensor, *, threshold: float) -> Correctness:
    cand = candidate.float()
    ref = reference.float()
    diff = (cand - ref).abs()
    cosine = F.cosine_similarity(cand.flatten(), ref.flatten(), dim=0).item()
    max_abs = diff.max().item()
    return Correctness(
        max_abs=float(max_abs),
        mean_abs=float(diff.mean().item()),
        cosine=float(cosine),
        passed=bool(cosine >= 0.9999 and max_abs <= threshold),
    )


def run_case(tokens: int, args: argparse.Namespace) -> Row:
    torch.manual_seed(args.seed + tokens)
    device = torch.device("cuda")
    local_dim = args.local_heads * args.head_dim
    full_dim = args.total_heads * args.head_dim
    x = torch.randn((tokens, args.q_lora_rank), device=device, dtype=torch.bfloat16)
    w = torch.randn((local_dim, args.q_lora_rank), device=device, dtype=torch.bfloat16)

    q_local = torch.empty((tokens, local_dim), device=device, dtype=torch.bfloat16)
    q_padded = torch.empty((tokens, args.total_heads, args.head_dim), device=device, dtype=torch.bfloat16)
    q_out = q_padded[
        :,
        args.tp_rank * args.local_heads : (args.tp_rank + 1) * args.local_heads,
        :,
    ]
    q_out_flat = torch.as_strided(q_out, (tokens, local_dim), (full_dim, 1))

    def baseline() -> torch.Tensor:
        torch.mm(x, w.t(), out=q_local)
        _rms_norm_rows(
            q_local,
            rows=tokens * args.local_heads,
            token_stride=local_dim,
            local_heads=args.local_heads,
            head_dim=args.head_dim,
            eps=args.eps,
        )
        q_out.copy_(q_local.view(tokens, args.local_heads, args.head_dim))
        return q_out

    def candidate() -> torch.Tensor:
        torch.mm(x, w.t(), out=q_out_flat)
        _rms_norm_rows(
            q_out,
            rows=tokens * args.local_heads,
            token_stride=full_dim,
            local_heads=args.local_heads,
            head_dim=args.head_dim,
            eps=args.eps,
        )
        return q_out

    ref = baseline().clone()
    got = candidate().clone()
    correctness = _correct(got, ref, threshold=args.max_abs_threshold)

    baseline_us = _time_graph(
        baseline,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )
    candidate_us = _time_graph(
        candidate,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )

    return Row(
        tokens=tokens,
        baseline_mm_copy_us=baseline_us,
        candidate_strided_us=candidate_us,
        speedup=baseline_us.median_us / candidate_us.median_us,
        correctness=correctness,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="1,2,4,8,16,20,24,32,40,48,56,64")
    parser.add_argument("--q-lora-rank", type=int, default=1024)
    parser.add_argument("--total-heads", type=int, default=64)
    parser.add_argument("--local-heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=512)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--eps", type=float, default=1.0e-6)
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
            f"M={row.tokens:3d} baseline={row.baseline_mm_copy_us.median_us:8.3f}us "
            f"candidate={row.candidate_strided_us.median_us:8.3f}us "
            f"speedup={row.speedup:.3f}x "
            f"max_abs={row.correctness.max_abs:.6f} cos={row.correctness.cosine:.9f}"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(
                {
                    "benchmark": "dsv4_wqb_bf16",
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
                "tokens\tbaseline_us\tcandidate_us\tspeedup\t"
                "max_abs\tmean_abs\tcosine\tpassed\n"
            )
            for row in rows:
                handle.write(
                    f"{row.tokens}\t{row.baseline_mm_copy_us.median_us:.6f}\t"
                    f"{row.candidate_strided_us.median_us:.6f}\t{row.speedup:.6f}\t"
                    f"{row.correctness.max_abs:.8f}\t{row.correctness.mean_abs:.8f}\t"
                    f"{row.correctness.cosine:.10f}\t{str(row.correctness.passed).lower()}\n"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
