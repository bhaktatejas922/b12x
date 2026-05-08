#!/usr/bin/env python3
"""Benchmark b12x PCIe allreduce against NCCL on real TP-style shapes.

Run with four local ranks, for example:

  torchrun --standalone --nproc_per_node=4 benchmarks/benchmark_pcie_allreduce.py
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import torch
import torch.distributed as dist

from b12x.distributed import PCIeOneshotAllReduce, parse_pcie_oneshot_max_size


HIDDEN_SIZE = 4096


@dataclass
class BenchResult:
    mode: str
    dtype: str
    size_bytes: int
    numel: int
    qwen_tokens: int | None
    warmup: int
    iters: int
    avg_ms: float
    payload_gbps: float
    correct: bool


def _parse_csv_ints(value: str) -> list[int]:
    if not value:
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _parse_size_csv(value: str) -> list[int]:
    sizes = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        parsed = parse_pcie_oneshot_max_size(part)
        if parsed is None:
            raise ValueError(f"size cannot be auto: {part!r}")
        sizes.append(parsed)
    return sizes


def _rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def _rank0_print(message: str) -> None:
    if _rank() == 0:
        print(message, flush=True)


def _local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))


def _dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"unsupported dtype {name}")


def _allclose(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype) -> bool:
    rtol = 0 if dtype is torch.float32 else 1e-2
    atol = 0 if dtype is torch.float32 else 1e-2
    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        return True
    except AssertionError:
        return False


def _time_cuda(fn: Callable[[], None], *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) / iters)


def _expected(numel: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    world = dist.get_world_size()
    total = world * (world + 1) / 2.0
    return torch.full((numel,), total, device=device, dtype=dtype)


def _input(numel: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.full((numel,), float(dist.get_rank() + 1), device=device, dtype=dtype)


def _bench_nccl_eager(inp: torch.Tensor, expected: torch.Tensor, warmup: int, iters: int) -> tuple[float, bool]:
    check = inp.clone()
    dist.all_reduce(check)
    correct = _allclose(check, expected, inp.dtype)

    work = inp.clone()

    def op() -> None:
        dist.all_reduce(work)

    return _time_cuda(op, warmup=warmup, iters=iters), correct


def _bench_nccl_graph(inp: torch.Tensor, expected: torch.Tensor, warmup: int, iters: int) -> tuple[float, bool]:
    work = inp.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dist.all_reduce(work)
    graph.replay()
    torch.cuda.synchronize()
    correct = _allclose(work, expected, inp.dtype)
    return _time_cuda(graph.replay, warmup=warmup, iters=iters), correct


def _bench_b12x_eager(
    runtime: PCIeOneshotAllReduce,
    inp: torch.Tensor,
    expected: torch.Tensor,
    warmup: int,
    iters: int,
) -> tuple[float, bool]:
    out = torch.empty_like(inp)
    runtime.all_reduce(inp, out=out)
    torch.cuda.synchronize()
    correct = _allclose(out, expected, inp.dtype)

    def op() -> None:
        runtime.all_reduce(inp, out=out)

    return _time_cuda(op, warmup=warmup, iters=iters), correct


def _bench_b12x_registered(
    runtime: PCIeOneshotAllReduce,
    inp: torch.Tensor,
    expected: torch.Tensor,
    warmup: int,
    iters: int,
) -> tuple[float, bool]:
    out = torch.empty_like(inp)
    peer_ptrs = runtime.register_tensor(inp)
    runtime.all_reduce(inp, out=out, peer_input_ptrs=peer_ptrs)
    torch.cuda.synchronize()
    correct = _allclose(out, expected, inp.dtype)

    def op() -> None:
        runtime.all_reduce(inp, out=out, peer_input_ptrs=peer_ptrs)

    return _time_cuda(op, warmup=warmup, iters=iters), correct


def _bench_b12x_rsag_registered(
    runtime: PCIeOneshotAllReduce,
    inp: torch.Tensor,
    expected: torch.Tensor,
    warmup: int,
    iters: int,
) -> tuple[float, bool]:
    out = torch.empty_like(inp)
    peer_input_ptrs = runtime.register_tensor(inp)
    peer_output_ptrs = runtime.register_tensor(out)
    runtime.all_reduce_rsag(
        inp,
        out=out,
        peer_input_ptrs=peer_input_ptrs,
        peer_output_ptrs=peer_output_ptrs,
    )
    torch.cuda.synchronize()
    correct = _allclose(out, expected, inp.dtype)

    def op() -> None:
        runtime.all_reduce_rsag(
            inp,
            out=out,
            peer_input_ptrs=peer_input_ptrs,
            peer_output_ptrs=peer_output_ptrs,
        )

    return _time_cuda(op, warmup=warmup, iters=iters), correct


def _bench_b12x_rsag_buffered(
    runtime: PCIeOneshotAllReduce,
    inp: torch.Tensor,
    expected: torch.Tensor,
    warmup: int,
    iters: int,
) -> tuple[float, bool]:
    out = torch.empty_like(inp)
    runtime.all_reduce_rsag_buffered(inp, out=out)
    torch.cuda.synchronize()
    correct = _allclose(out, expected, inp.dtype)

    def op() -> None:
        runtime.all_reduce_rsag_buffered(inp, out=out)

    return _time_cuda(op, warmup=warmup, iters=iters), correct


def _bench_b12x_rsag_inplace_registered(
    runtime: PCIeOneshotAllReduce,
    inp: torch.Tensor,
    expected: torch.Tensor,
    warmup: int,
    iters: int,
) -> tuple[float, bool]:
    old_state = (
        runtime.inplace_rsag_enabled,
        runtime.inplace_rsag_registered_enabled,
        runtime.inplace_rsag_min_size,
        runtime.oneshot_route_max_size,
    )
    runtime.inplace_rsag_enabled = True
    runtime.inplace_rsag_registered_enabled = True
    runtime.inplace_rsag_min_size = 0
    runtime.oneshot_route_max_size = -1
    try:
        runtime.register_tensor(inp)
        runtime.all_reduce_rsag_inplace(inp)
        torch.cuda.synchronize()
        correct = _allclose(inp, expected, inp.dtype)

        def op() -> None:
            runtime.all_reduce_rsag_inplace(inp)

        return _time_cuda(op, warmup=warmup, iters=iters), correct
    finally:
        (
            runtime.inplace_rsag_enabled,
            runtime.inplace_rsag_registered_enabled,
            runtime.inplace_rsag_min_size,
            runtime.oneshot_route_max_size,
        ) = old_state


def _bench_b12x_rsag_inplace_registered_cold_pool(
    runtime: PCIeOneshotAllReduce,
    numel: int,
    dtype: torch.dtype,
    device: torch.device,
    expected: torch.Tensor,
    *,
    pool_size: int,
) -> tuple[float, bool]:
    """Time first-use registered in-place RSAG over a tensor pool.

    The normal benchmark registers one stable pointer and then measures the
    kernel hot loop. Serving prefill creates many transient hidden-state
    tensors, so this mode includes the first-use IPC registration path. It is
    the fast gate for `B12X_PCIE_REGISTER_SYMMETRIC_OFFSETS`.
    """

    old_state = (
        runtime.inplace_rsag_enabled,
        runtime.inplace_rsag_registered_enabled,
        runtime.inplace_rsag_min_size,
        runtime.oneshot_route_max_size,
    )
    runtime.inplace_rsag_enabled = True
    runtime.inplace_rsag_registered_enabled = True
    runtime.inplace_rsag_min_size = 0
    runtime.oneshot_route_max_size = -1
    try:
        warm = _input(numel, dtype, device)
        runtime.all_reduce_inplace(warm)
        torch.cuda.synchronize()

        pool = [_input(numel, dtype, device) for _ in range(max(1, pool_size))]
        dist.barrier()
        started = time.perf_counter()
        for tensor in pool:
            runtime.all_reduce_inplace(tensor)
        torch.cuda.synchronize()
        dist.barrier()
        elapsed_ms = (time.perf_counter() - started) * 1000.0 / len(pool)
        correct = all(_allclose(tensor, expected, dtype) for tensor in pool)
        return elapsed_ms, correct
    finally:
        (
            runtime.inplace_rsag_enabled,
            runtime.inplace_rsag_registered_enabled,
            runtime.inplace_rsag_min_size,
            runtime.oneshot_route_max_size,
        ) = old_state


def _bench_b12x_graph(
    runtime: PCIeOneshotAllReduce,
    inp: torch.Tensor,
    expected: torch.Tensor,
    warmup: int,
    iters: int,
) -> tuple[float, bool]:
    out = torch.empty_like(inp)
    graph = torch.cuda.CUDAGraph()
    with runtime.capture():
        with torch.cuda.graph(graph):
            runtime.all_reduce(inp, out=out)
    graph.replay()
    torch.cuda.synchronize()
    correct = _allclose(out, expected, inp.dtype)
    return _time_cuda(graph.replay, warmup=warmup, iters=iters), correct


def _result(
    *,
    mode: str,
    dtype_name: str,
    size_bytes: int,
    numel: int,
    qwen_tokens: int | None,
    warmup: int,
    iters: int,
    avg_ms: float,
    correct: bool,
) -> BenchResult:
    payload_gbps = (size_bytes / 1e9) / (avg_ms / 1000.0) if avg_ms > 0 else 0.0
    return BenchResult(
        mode=mode,
        dtype=dtype_name,
        size_bytes=size_bytes,
        numel=numel,
        qwen_tokens=qwen_tokens,
        warmup=warmup,
        iters=iters,
        avg_ms=avg_ms,
        payload_gbps=payload_gbps,
        correct=correct,
    )


def _iter_shapes(dtype: torch.dtype, qwen_tokens: Iterable[int], byte_sizes: Iterable[int]) -> list[tuple[int, int | None]]:
    element_size = torch.tensor([], dtype=dtype).element_size()
    shapes: list[tuple[int, int | None]] = []
    seen: set[int] = set()
    for tokens in qwen_tokens:
        size_bytes = int(tokens) * HIDDEN_SIZE * element_size
        if size_bytes not in seen:
            shapes.append((size_bytes, int(tokens)))
            seen.add(size_bytes)
    for size_bytes in byte_sizes:
        aligned = (int(size_bytes) // 16) * 16
        if aligned > 0 and aligned not in seen:
            shapes.append((aligned, None))
            seen.add(aligned)
    return shapes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument(
        "--qwen-tokens",
        default="1024,2048,4096,8192,16384,32768,65536",
        help="Comma-separated token counts for [tokens,4096] TP hidden-state tensors.",
    )
    parser.add_argument(
        "--sizes",
        default="16KB,64KB,256KB,1MB,2MB,4MB,8MB,16MB,32MB,64MB,128MB,256MB",
        help="Comma-separated raw payload byte sizes.",
    )
    parser.add_argument(
        "--modes",
        default=(
            "nccl-eager,nccl-graph,b12x-eager,b12x-graph,b12x-registered,"
            "b12x-rsag-registered,b12x-rsag-buffered,b12x-rsag-inplace-registered"
        ),
        help="Comma-separated benchmark modes.",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--churn-pool-size",
        type=int,
        default=32,
        help="Tensor count for first-use registration churn modes.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    local_rank = _local_rank()
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
    dtype = _dtype(args.dtype)
    modes = {mode.strip() for mode in args.modes.split(",") if mode.strip()}

    results: list[BenchResult] = []
    shapes = _iter_shapes(dtype, _parse_csv_ints(args.qwen_tokens), _parse_size_csv(args.sizes))
    max_shape_bytes = max((size_bytes for size_bytes, _ in shapes), default=8 * 1024 * 1024)
    runtime = PCIeOneshotAllReduce.from_process_group(
        process_group=dist.group.WORLD,
        device=device,
        max_input_bytes=max_shape_bytes,
        max_size=1 << 60,
    )
    props = torch.cuda.get_device_properties(device)
    _rank0_print(
        f"device={props.name} cc={props.major}.{props.minor} world={dist.get_world_size()} "
        f"dtype={args.dtype} shapes={len(shapes)}"
    )

    try:
        for size_bytes, qwen_tokens in shapes:
            element_size = torch.tensor([], dtype=dtype).element_size()
            numel = size_bytes // element_size
            size_bytes = numel * element_size
            inp = _input(numel, dtype, device)
            expected = _expected(numel, dtype, device)
            dist.barrier()

            benches: list[tuple[str, Callable[[], tuple[float, bool]]]] = []
            if "nccl-eager" in modes:
                benches.append(("nccl-eager", lambda inp=inp, expected=expected: _bench_nccl_eager(inp, expected, args.warmup, args.iters)))
            if "nccl-graph" in modes:
                benches.append(("nccl-graph", lambda inp=inp, expected=expected: _bench_nccl_graph(inp, expected, args.warmup, args.iters)))
            if "b12x-eager" in modes and runtime.should_allreduce(inp):
                benches.append(("b12x-eager", lambda inp=inp, expected=expected: _bench_b12x_eager(runtime, inp, expected, args.warmup, args.iters)))
            if "b12x-graph" in modes and runtime.should_allreduce(inp):
                benches.append(("b12x-graph", lambda inp=inp, expected=expected: _bench_b12x_graph(runtime, inp, expected, args.warmup, args.iters)))
            if "b12x-registered" in modes and runtime.should_allreduce(inp):
                benches.append(("b12x-registered", lambda inp=inp, expected=expected: _bench_b12x_registered(runtime, inp, expected, args.warmup, args.iters)))
            if "b12x-rsag-registered" in modes and runtime.should_allreduce(inp):
                benches.append(("b12x-rsag-registered", lambda inp=inp, expected=expected: _bench_b12x_rsag_registered(runtime, inp, expected, args.warmup, args.iters)))
            if "b12x-rsag-buffered" in modes and runtime.should_allreduce(inp):
                benches.append(("b12x-rsag-buffered", lambda inp=inp, expected=expected: _bench_b12x_rsag_buffered(runtime, inp, expected, args.warmup, args.iters)))
            if "b12x-rsag-inplace-registered" in modes and runtime.should_allreduce(inp):
                benches.append(("b12x-rsag-inplace-registered", lambda inp=inp, expected=expected: _bench_b12x_rsag_inplace_registered(runtime, inp, expected, args.warmup, args.iters)))
            if "b12x-rsag-inplace-registered-cold-pool" in modes and runtime.should_allreduce(inp):
                benches.append((
                    "b12x-rsag-inplace-registered-cold-pool",
                    lambda numel=numel, expected=expected: _bench_b12x_rsag_inplace_registered_cold_pool(
                        runtime,
                        numel,
                        dtype,
                        device,
                        expected,
                        pool_size=args.churn_pool_size,
                    ),
                ))

            for mode, bench in benches:
                dist.barrier()
                started = time.perf_counter()
                avg_ms, correct = bench()
                dist.barrier()
                elapsed = time.perf_counter() - started
                result = _result(
                    mode=mode,
                    dtype_name=args.dtype,
                    size_bytes=size_bytes,
                    numel=numel,
                    qwen_tokens=qwen_tokens,
                    warmup=args.warmup,
                    iters=args.iters,
                    avg_ms=avg_ms,
                    correct=correct,
                )
                results.append(result)
                _rank0_print(
                    f"{mode:15s} bytes={size_bytes:10d} tokens={str(qwen_tokens):>6s} "
                    f"avg_ms={avg_ms:8.4f} payload_gbps={result.payload_gbps:8.2f} "
                    f"correct={correct} wall={elapsed:.2f}s"
                )
    finally:
        runtime.close()
        dist.destroy_process_group()

    if args.output and rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(result) for result in results]
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
