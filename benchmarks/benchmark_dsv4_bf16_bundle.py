#!/usr/bin/env python3
"""Paired DSv4 Flash BF16 decode bundle benchmark.

This combines the two default-off DSv4 BF16 serving candidates that already
have isolated wins:

* ``wq_b`` writes directly into the TP slice of padded ``q_out`` and normalizes
  with a strided per-head RMSNorm.
* ``wo_a`` replaces the baseline einsum with two flat-output GEMMs, optionally
  overlapped on a second stream, before the unchanged ``wo_b`` GEMM.

The benchmark intentionally excludes attention, compressor, indexer, and RoPE
work that is unchanged by these flags. It answers whether the two BF16 changes
add cleanly when replayed as one CUDA graph on live DSv4 decode row buckets.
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


@triton.jit
def _rms_norm_rows_kernel(
    x_ptr,
    eps: tl.constexpr,
    token_stride: tl.constexpr,
    local_heads: tl.constexpr,
    dim: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // local_heads
    head = row - token * local_heads
    offs = tl.arange(0, block_size)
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
    baseline_us: Timing
    candidate_prealloc_us: Timing
    candidate_alloc_us: Timing
    speedup_prealloc: float
    speedup_alloc: float
    q_prealloc_correctness: Correctness
    out_prealloc_correctness: Correctness
    q_alloc_correctness: Correctness
    out_alloc_correctness: Correctness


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


def _time_graph(
    fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    *,
    warmup: int,
    iters: int,
    samples: int,
) -> Timing:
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
        block_size=triton.next_power_of_2(head_dim),
        num_warps=8,
    )
    return x


def _correct(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    *,
    max_abs_threshold: float,
    cosine_threshold: float,
) -> Correctness:
    cand = candidate.float().reshape(-1)
    ref = reference.float().reshape(-1)
    diff = (cand - ref).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cosine = float(F.cosine_similarity(cand, ref, dim=0).item())
    return Correctness(
        max_abs=max_abs,
        mean_abs=mean_abs,
        cosine=cosine,
        passed=bool(cosine >= cosine_threshold and max_abs <= max_abs_threshold),
    )


def run_case(tokens: int, args: argparse.Namespace) -> Row:
    torch.manual_seed(args.seed + tokens)
    device = torch.device("cuda")
    local_q_dim = args.local_heads * args.head_dim
    full_q_dim = args.total_heads * args.head_dim
    wo_in_dim = args.groups * args.wo_rank

    q_lora = torch.randn(
        (tokens, args.q_lora_rank), device=device, dtype=torch.bfloat16
    )
    wq_b = torch.randn(
        (local_q_dim, args.q_lora_rank), device=device, dtype=torch.bfloat16
    )
    attn_o = torch.randn(
        (tokens, args.groups, args.wo_group_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    wo_a = torch.randn(
        (args.groups, args.wo_rank, args.wo_group_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    wo_b = torch.randn(
        (args.hidden, wo_in_dim), device=device, dtype=torch.bfloat16
    )

    q_local = torch.empty((tokens, local_q_dim), device=device, dtype=torch.bfloat16)
    q_padded_base = torch.empty(
        (tokens, args.total_heads, args.head_dim), device=device, dtype=torch.bfloat16
    )
    q_padded_prealloc = torch.empty_like(q_padded_base)
    q_padded_alloc = torch.empty_like(q_padded_base)
    tp_start = args.tp_rank * args.local_heads
    tp_stop = tp_start + args.local_heads
    q_out_base = q_padded_base[:, tp_start:tp_stop, :]
    q_out_prealloc = q_padded_prealloc[:, tp_start:tp_stop, :]
    q_out_alloc = q_padded_alloc[:, tp_start:tp_stop, :]
    q_out_prealloc_flat = torch.as_strided(
        q_out_prealloc, (tokens, local_q_dim), (full_q_dim, 1)
    )
    q_out_alloc_flat = torch.as_strided(
        q_out_alloc, (tokens, local_q_dim), (full_q_dim, 1)
    )

    wo_flat_base = torch.empty((tokens, wo_in_dim), device=device, dtype=torch.bfloat16)
    wo_flat_prealloc = torch.empty_like(wo_flat_base)
    out_base = torch.empty((tokens, args.hidden), device=device, dtype=torch.bfloat16)
    out_prealloc = torch.empty_like(out_base)
    out_alloc = torch.empty_like(out_base)
    aux_stream = torch.cuda.Stream()
    current_stream = torch.cuda.current_stream()

    def _baseline_wo_a() -> torch.Tensor:
        return torch.einsum("tgd,grd->tgr", attn_o, wo_a).flatten(1)

    def _candidate_wo_a(flat: torch.Tensor) -> torch.Tensor:
        if args.groups == 2 and args.parallel_wo_a:
            aux_stream.wait_stream(current_stream)
            torch.mm(attn_o[:, 0, :], wo_a[0].t(), out=flat[:, : args.wo_rank])
            with torch.cuda.stream(aux_stream):
                torch.mm(
                    attn_o[:, 1, :],
                    wo_a[1].t(),
                    out=flat[:, args.wo_rank : 2 * args.wo_rank],
                )
            current_stream.wait_stream(aux_stream)
        else:
            for group in range(args.groups):
                start = group * args.wo_rank
                stop = start + args.wo_rank
                torch.mm(attn_o[:, group, :], wo_a[group].t(), out=flat[:, start:stop])
        return flat

    def baseline() -> tuple[torch.Tensor, torch.Tensor]:
        torch.mm(q_lora, wq_b.t(), out=q_local)
        _rms_norm_rows(
            q_local,
            rows=tokens * args.local_heads,
            token_stride=local_q_dim,
            local_heads=args.local_heads,
            head_dim=args.head_dim,
            eps=args.eps,
        )
        q_out_base.copy_(q_local.view(tokens, args.local_heads, args.head_dim))
        wo_flat_base.copy_(_baseline_wo_a())
        torch.mm(wo_flat_base, wo_b.t(), out=out_base)
        return q_out_base, out_base

    def candidate_prealloc() -> tuple[torch.Tensor, torch.Tensor]:
        torch.mm(q_lora, wq_b.t(), out=q_out_prealloc_flat)
        _rms_norm_rows(
            q_out_prealloc,
            rows=tokens * args.local_heads,
            token_stride=full_q_dim,
            local_heads=args.local_heads,
            head_dim=args.head_dim,
            eps=args.eps,
        )
        flat = _candidate_wo_a(wo_flat_prealloc)
        torch.mm(flat, wo_b.t(), out=out_prealloc)
        return q_out_prealloc, out_prealloc

    def candidate_alloc() -> tuple[torch.Tensor, torch.Tensor]:
        torch.mm(q_lora, wq_b.t(), out=q_out_alloc_flat)
        _rms_norm_rows(
            q_out_alloc,
            rows=tokens * args.local_heads,
            token_stride=full_q_dim,
            local_heads=args.local_heads,
            head_dim=args.head_dim,
            eps=args.eps,
        )
        flat = torch.empty((tokens, wo_in_dim), device=device, dtype=torch.bfloat16)
        flat = _candidate_wo_a(flat)
        torch.mm(flat, wo_b.t(), out=out_alloc)
        return q_out_alloc, out_alloc

    q_ref, out_ref = baseline()
    q_ref = q_ref.clone()
    out_ref = out_ref.clone()
    q_pre, out_pre = candidate_prealloc()
    q_alloc, out_alloc_ref = candidate_alloc()

    q_pre_correctness = _correct(
        q_pre,
        q_ref,
        max_abs_threshold=args.q_max_abs_threshold,
        cosine_threshold=args.cosine_threshold,
    )
    out_pre_correctness = _correct(
        out_pre,
        out_ref,
        max_abs_threshold=args.out_max_abs_threshold,
        cosine_threshold=args.out_cosine_threshold,
    )
    q_alloc_correctness = _correct(
        q_alloc,
        q_ref,
        max_abs_threshold=args.q_max_abs_threshold,
        cosine_threshold=args.cosine_threshold,
    )
    out_alloc_correctness = _correct(
        out_alloc_ref,
        out_ref,
        max_abs_threshold=args.out_max_abs_threshold,
        cosine_threshold=args.out_cosine_threshold,
    )

    baseline_us = _time_graph(
        baseline, warmup=args.warmup, iters=args.iters, samples=args.samples
    )
    candidate_prealloc_us = _time_graph(
        candidate_prealloc,
        warmup=args.warmup,
        iters=args.iters,
        samples=args.samples,
    )
    candidate_alloc_us = _time_graph(
        candidate_alloc, warmup=args.warmup, iters=args.iters, samples=args.samples
    )

    return Row(
        tokens=tokens,
        baseline_us=baseline_us,
        candidate_prealloc_us=candidate_prealloc_us,
        candidate_alloc_us=candidate_alloc_us,
        speedup_prealloc=baseline_us.median_us / candidate_prealloc_us.median_us,
        speedup_alloc=baseline_us.median_us / candidate_alloc_us.median_us,
        q_prealloc_correctness=q_pre_correctness,
        out_prealloc_correctness=out_pre_correctness,
        q_alloc_correctness=q_alloc_correctness,
        out_alloc_correctness=out_alloc_correctness,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="20,24,28,40,48,56,64")
    parser.add_argument("--q-lora-rank", type=int, default=1024)
    parser.add_argument("--total-heads", type=int, default=64)
    parser.add_argument("--local-heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=512)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--wo-group-dim", type=int, default=4096)
    parser.add_argument("--wo-rank", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--eps", type=float, default=1.0e-6)
    parser.add_argument("--parallel-wo-a", action="store_true", default=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--cosine-threshold", type=float, default=0.9999)
    parser.add_argument("--out-cosine-threshold", type=float, default=0.9999)
    parser.add_argument("--q-max-abs-threshold", type=float, default=0.0)
    parser.add_argument("--out-max-abs-threshold", type=float, default=512.0)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    return parser.parse_args()


def _row_passed(row: Row) -> bool:
    return (
        row.q_prealloc_correctness.passed
        and row.out_prealloc_correctness.passed
        and row.q_alloc_correctness.passed
        and row.out_alloc_correctness.passed
        and row.speedup_alloc >= 1.0
    )


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_grad_enabled(False)
    rows = [run_case(tokens, args) for tokens in _parse_ints(args.tokens)]
    for row in rows:
        print(
            f"M={row.tokens:3d} "
            f"base={row.baseline_us.median_us:8.3f}us "
            f"prealloc={row.candidate_prealloc_us.median_us:8.3f}us "
            f"alloc={row.candidate_alloc_us.median_us:8.3f}us "
            f"speedup_pre={row.speedup_prealloc:.3f}x "
            f"speedup_alloc={row.speedup_alloc:.3f}x "
            f"q_abs={row.q_alloc_correctness.max_abs:.3f} "
            f"out_abs={row.out_alloc_correctness.max_abs:.3f} "
            f"pass={_row_passed(row)}",
            flush=True,
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "benchmark": "dsv4_bf16_decode_bundle",
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "rows": [asdict(row) for row in rows],
        }
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")

    if args.output_tsv is not None:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w") as handle:
            handle.write(
                "tokens\tbaseline_us\tcandidate_prealloc_us\tcandidate_alloc_us\t"
                "speedup_prealloc\tspeedup_alloc\t"
                "q_alloc_max_abs\tq_alloc_cosine\tq_alloc_passed\t"
                "out_alloc_max_abs\tout_alloc_cosine\tout_alloc_passed\tpassed\n"
            )
            for row in rows:
                handle.write(
                    f"{row.tokens}\t{row.baseline_us.median_us:.6f}\t"
                    f"{row.candidate_prealloc_us.median_us:.6f}\t"
                    f"{row.candidate_alloc_us.median_us:.6f}\t"
                    f"{row.speedup_prealloc:.6f}\t{row.speedup_alloc:.6f}\t"
                    f"{row.q_alloc_correctness.max_abs:.8f}\t"
                    f"{row.q_alloc_correctness.cosine:.10f}\t"
                    f"{str(row.q_alloc_correctness.passed).lower()}\t"
                    f"{row.out_alloc_correctness.max_abs:.8f}\t"
                    f"{row.out_alloc_correctness.cosine:.10f}\t"
                    f"{str(row.out_alloc_correctness.passed).lower()}\t"
                    f"{str(_row_passed(row)).lower()}\n"
                )

    return 0 if all(_row_passed(row) for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
