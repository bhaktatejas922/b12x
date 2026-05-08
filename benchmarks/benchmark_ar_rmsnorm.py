#!/usr/bin/env python3
"""Benchmark allreduce + fused residual RMSNorm on Qwen hidden-state shapes.

Run with four local ranks, for example:

  torchrun --standalone --nproc_per_node=4 \
    benchmarks/benchmark_ar_rmsnorm.py --tokens 1024,8192,65536
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist

from b12x.distributed import PCIeOneshotAllReduce

try:
    from sgl_kernel import fused_add_rmsnorm
except Exception as exc:  # pragma: no cover - depends on serving image
    fused_add_rmsnorm = None
    _SGL_KERNEL_IMPORT_ERROR = exc
else:
    _SGL_KERNEL_IMPORT_ERROR = None


HIDDEN_SIZE = 4096
DTYPE = torch.bfloat16


@dataclass
class BenchResult:
    mode: str
    tokens: int
    hidden_size: int
    dtype: str
    size_bytes: int
    warmup: int
    iters: int
    avg_ms: float
    median_ms: float
    p90_ms: float
    correct: bool
    max_abs: float
    mean_abs: float
    max_rel: float
    norm_max_abs: float
    norm_mean_abs: float
    norm_max_rel: float
    residual_max_abs: float
    residual_mean_abs: float
    residual_max_rel: float


def _parse_csv_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))


def _rank0_print(message: str) -> None:
    if dist.get_rank() == 0:
        print(message, flush=True)


def _make_rank_input(tokens: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(1000 + dist.get_rank())
    return torch.randn((tokens, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=gen).to(DTYPE)


def _make_shared_tensor(tokens: int, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return torch.randn((tokens, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=gen).to(DTYPE)


def _make_weight(device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(3000)
    return torch.randn((HIDDEN_SIZE,), device=device, dtype=torch.float32, generator=gen).to(DTYPE)


def _run_nccl_fused(
    base: torch.Tensor,
    residual_base: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = base.clone()
    residual = residual_base.clone()
    dist.all_reduce(x)
    fused_add_rmsnorm(x, residual, weight, eps)
    return x, residual


def _run_b12x_inplace_fused(
    runtime: PCIeOneshotAllReduce,
    base: torch.Tensor,
    residual_base: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = base.clone()
    residual = residual_base.clone()
    runtime.all_reduce_inplace(x)
    fused_add_rmsnorm(x, residual, weight, eps)
    return x, residual


def _diff(
    actual: tuple[torch.Tensor, torch.Tensor],
    expected: tuple[torch.Tensor, torch.Tensor],
) -> tuple[bool, dict[str, float]]:
    def stats(name: str, lhs: torch.Tensor, rhs: torch.Tensor) -> dict[str, float]:
        delta = (lhs.float() - rhs.float()).abs()
        rel = delta / rhs.float().abs().clamp_min(1e-6)
        return {
            f"{name}_max_abs": float(delta.max().item()),
            f"{name}_mean_abs": float(delta.mean().item()),
            f"{name}_max_rel": float(rel.max().item()),
        }

    metrics = {}
    metrics.update(stats("norm", actual[0], expected[0]))
    metrics.update(stats("residual", actual[1], expected[1]))
    actual_all = torch.cat([actual[0].float().flatten(), actual[1].float().flatten()])
    expected_all = torch.cat([expected[0].float().flatten(), expected[1].float().flatten()])
    delta = (actual_all - expected_all).abs()
    rel = delta / expected_all.abs().clamp_min(1e-6)
    metrics["max_abs"] = float(delta.max().item())
    metrics["mean_abs"] = float(delta.mean().item())
    metrics["max_rel"] = float(rel.max().item())
    try:
        torch.testing.assert_close(actual[0], expected[0], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(actual[1], expected[1], rtol=2e-2, atol=1.25e-1)
        correct = True
    except AssertionError:
        correct = False
    return correct, metrics


def _time_cuda(
    prep: Callable[[], None],
    op: Callable[[], None],
    *,
    warmup: int,
    iters: int,
) -> tuple[float, float, float]:
    for _ in range(warmup):
        prep()
        op()
    torch.cuda.synchronize()

    samples: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        prep()
        start.record()
        op()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    avg = float(sum(samples) / len(samples))
    median = float(statistics.median(samples))
    p90 = float(sorted(samples)[max(0, int(0.9 * len(samples)) - 1)])
    return avg, median, p90


def _bench_nccl_fused(
    base: torch.Tensor,
    residual_base: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    warmup: int,
    iters: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], float, float, float]:
    work = torch.empty_like(base)
    residual = torch.empty_like(residual_base)

    def prep() -> None:
        work.copy_(base)
        residual.copy_(residual_base)

    def op() -> None:
        dist.all_reduce(work)
        fused_add_rmsnorm(work, residual, weight, eps)

    avg, median, p90 = _time_cuda(prep, op, warmup=warmup, iters=iters)
    prep()
    op()
    torch.cuda.synchronize()
    return (work.clone(), residual.clone()), avg, median, p90


def _bench_b12x_inplace_fused(
    runtime: PCIeOneshotAllReduce,
    base: torch.Tensor,
    residual_base: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    warmup: int,
    iters: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], float, float, float]:
    work = torch.empty_like(base)
    residual = torch.empty_like(residual_base)
    runtime.register_tensor(work)

    def prep() -> None:
        work.copy_(base)
        residual.copy_(residual_base)

    def op() -> None:
        runtime.all_reduce_inplace(work)
        fused_add_rmsnorm(work, residual, weight, eps)

    avg, median, p90 = _time_cuda(prep, op, warmup=warmup, iters=iters)
    prep()
    op()
    torch.cuda.synchronize()
    return (work.clone(), residual.clone()), avg, median, p90


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="1024,8192,65536")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if fused_add_rmsnorm is None:
        raise SystemExit(f"failed to import sgl_kernel.fused_add_rmsnorm: {_SGL_KERNEL_IMPORT_ERROR}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    local_rank = _local_rank()
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)

    tokens_list = _parse_csv_ints(args.tokens)
    max_size_bytes = max(tokens_list) * HIDDEN_SIZE * torch.tensor([], dtype=DTYPE).element_size()
    runtime = PCIeOneshotAllReduce.from_process_group(
        process_group=dist.group.WORLD,
        device=device,
        max_input_bytes=1 * 1024 * 1024,
        eager_buffer_bytes=1 * 1024 * 1024,
        max_size=max_size_bytes,
    )
    runtime.inplace_rsag_enabled = True
    runtime.inplace_rsag_registered_enabled = True
    runtime.inplace_rsag_min_size = 0
    runtime.oneshot_route_max_size = -1

    props = torch.cuda.get_device_properties(device)
    _rank0_print(
        f"device={props.name} cc={props.major}.{props.minor} "
        f"world={dist.get_world_size()} dtype=bf16 hidden={HIDDEN_SIZE}"
    )

    results: list[BenchResult] = []
    try:
        for tokens in tokens_list:
            base = _make_rank_input(tokens, device)
            residual_base = _make_shared_tensor(tokens, device, seed=2000)
            weight = _make_weight(device)
            size_bytes = base.numel() * base.element_size()
            dist.barrier()

            reference = _run_nccl_fused(base, residual_base, weight, args.eps)
            candidate = _run_b12x_inplace_fused(runtime, base, residual_base, weight, args.eps)
            correct, metrics = _diff(candidate, reference)
            if not correct:
                _rank0_print(
                    f"correctness failed mode=b12x_inplace_rsag+sgl_norm tokens={tokens} "
                    f"norm_max_abs={metrics['norm_max_abs']:.6f} "
                    f"residual_max_abs={metrics['residual_max_abs']:.6f} "
                    f"mean_abs={metrics['mean_abs']:.6f}"
                )

            benches = [
                ("nccl_fused_add_rmsnorm", _bench_nccl_fused),
                ("b12x_inplace_rsag_fused_add_rmsnorm", _bench_b12x_inplace_fused),
            ]
            baseline_outputs = None
            for mode, bench in benches:
                dist.barrier()
                started = time.perf_counter()
                if mode.startswith("nccl"):
                    outputs, avg_ms, median_ms, p90_ms = bench(
                        base, residual_base, weight, args.eps, args.warmup, args.iters
                    )
                    mode_correct = True
                    mode_metrics = {
                        "max_abs": 0.0,
                        "mean_abs": 0.0,
                        "max_rel": 0.0,
                        "norm_max_abs": 0.0,
                        "norm_mean_abs": 0.0,
                        "norm_max_rel": 0.0,
                        "residual_max_abs": 0.0,
                        "residual_mean_abs": 0.0,
                        "residual_max_rel": 0.0,
                    }
                    baseline_outputs = outputs
                else:
                    outputs, avg_ms, median_ms, p90_ms = bench(
                        runtime,
                        base,
                        residual_base,
                        weight,
                        args.eps,
                        args.warmup,
                        args.iters,
                    )
                    assert baseline_outputs is not None
                    mode_correct, mode_metrics = _diff(
                        outputs, baseline_outputs
                    )
                dist.barrier()
                wall = time.perf_counter() - started
                result = BenchResult(
                    mode=mode,
                    tokens=tokens,
                    hidden_size=HIDDEN_SIZE,
                    dtype="bf16",
                    size_bytes=size_bytes,
                    warmup=args.warmup,
                    iters=args.iters,
                    avg_ms=avg_ms,
                    median_ms=median_ms,
                    p90_ms=p90_ms,
                    correct=mode_correct,
                    max_abs=mode_metrics["max_abs"],
                    mean_abs=mode_metrics["mean_abs"],
                    max_rel=mode_metrics["max_rel"],
                    norm_max_abs=mode_metrics["norm_max_abs"],
                    norm_mean_abs=mode_metrics["norm_mean_abs"],
                    norm_max_rel=mode_metrics["norm_max_rel"],
                    residual_max_abs=mode_metrics["residual_max_abs"],
                    residual_mean_abs=mode_metrics["residual_mean_abs"],
                    residual_max_rel=mode_metrics["residual_max_rel"],
                )
                results.append(result)
                _rank0_print(
                    f"{mode:38s} tokens={tokens:6d} bytes={size_bytes:10d} "
                    f"avg_ms={avg_ms:8.4f} median_ms={median_ms:8.4f} "
                    f"p90_ms={p90_ms:8.4f} correct={mode_correct} wall={wall:.2f}s"
                )
    finally:
        runtime.close()
        dist.destroy_process_group()

    if args.output and _local_rank() == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps([asdict(result) for result in results], indent=2, sort_keys=True) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
