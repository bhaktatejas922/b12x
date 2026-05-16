#!/usr/bin/env python3
"""Microbenchmark DSv4 TP allreduce plus MHC post.

Run inside the SGLang/B12X container with four visible GPUs:

  torchrun --standalone --nproc_per_node=4 \
    /opt/b12x/benchmarks/benchmark_dsv4_ar_hc_post.py \
    --tokens 1,4,5,8,16,32 --mode graph

The serving hot pair is:
  BF16 TP allreduce of x_partial [T, 4096]
  MHC post: out[t, j, h] = post[t, j] * x_sum[t, h]
                       + sum_i comb[t, i, j] * residual[t, i, h]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from dataclasses import asdict, dataclass
from typing import Callable

import torch
import torch.distributed as dist

from b12x.distributed.pcie_oneshot import PCIeOneshotAllReduce


def _load_cudart_global() -> None:
    """TileLang resolves CUDA runtime symbols from RTLD_DEFAULT at import time."""

    candidates = (
        "/usr/local/cuda/lib64/libcudart.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.13",
        "/usr/local/cuda/lib64/libcudart.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcudart.so",
    )
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            return
        except OSError:
            continue


_load_cudart_global()
from sglang.srt.layers.mhc import mhc_post_tilelang


@dataclass
class Result:
    tokens: int
    mode: str
    nccl_ar_us: float
    b12x_ar_us: float
    mhc_post_us: float
    nccl_pair_us: float
    b12x_pair_us: float
    fused_pair_us: float
    b12x_pair_speedup_vs_nccl_pair: float
    b12x_ar_speedup_vs_nccl_ar: float
    fused_speedup_vs_b12x_pair: float
    fused_speedup_vs_nccl_pair: float
    max_abs_b12x_vs_nccl: float
    mean_abs_b12x_vs_nccl: float
    max_abs_fused_vs_nccl: float
    mean_abs_fused_vs_nccl: float


def _local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))


def _parse_tokens(raw: str) -> list[int]:
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def _max_rank_float(value: float, device: torch.device) -> float:
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _max_rank_tensor(value: torch.Tensor) -> float:
    t = value.detach().abs().max().float()
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _mean_rank_tensor(value: torch.Tensor) -> float:
    t = value.detach().abs().mean().float()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t / dist.get_world_size()).item())


def _time_eager(fn: Callable[[], None], iters: int, warmup: int, device: torch.device) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize(device)
    return _max_rank_float(start.elapsed_time(end) * 1000.0 / iters, device)


def _capture_graph(fn: Callable[[], None], runtime: PCIeOneshotAllReduce | None = None) -> torch.cuda.CUDAGraph:
    graph = torch.cuda.CUDAGraph()
    if runtime is None:
        with torch.cuda.graph(graph):
            fn()
    else:
        with runtime.capture():
            with torch.cuda.graph(graph):
                fn()
    return graph


def _time_graph(
    fn: Callable[[], None],
    iters: int,
    warmup: int,
    device: torch.device,
    runtime: PCIeOneshotAllReduce | None = None,
) -> float:
    graph = _capture_graph(fn, runtime=runtime)
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize(device)
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize(device)
    return _max_rank_float(start.elapsed_time(end) * 1000.0 / iters, device)


def _time(
    mode: str,
    fn: Callable[[], None],
    iters: int,
    warmup: int,
    device: torch.device,
    runtime: PCIeOneshotAllReduce | None = None,
) -> float:
    if mode == "eager":
        return _time_eager(fn, iters=iters, warmup=warmup, device=device)
    return _time_graph(fn, iters=iters, warmup=warmup, device=device, runtime=runtime)


def _make_inputs(tokens: int, hidden: int, hc: int, device: torch.device):
    rank = dist.get_rank()
    gen = torch.Generator(device=device)
    gen.manual_seed(20260511 + rank * 17 + tokens)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device, generator=gen)
    residual = torch.randn(tokens, hc, hidden, dtype=torch.bfloat16, device=device, generator=gen)
    post = torch.randn(tokens, hc, dtype=torch.float32, device=device, generator=gen) * 0.25
    comb = torch.randn(tokens, hc, hc, dtype=torch.float32, device=device, generator=gen) * 0.25
    return x, residual, post, comb


def bench_one(
    tokens: int,
    *,
    hidden: int,
    hc: int,
    mode: str,
    iters: int,
    warmup: int,
    eager_buffer_bytes: int,
    max_size_bytes: int,
    device: torch.device,
    exchange_group,
    nccl_group,
) -> Result:
    x, residual, post, comb = _make_inputs(tokens, hidden, hc, device)
    nccl_x = torch.empty_like(x)
    nccl_pair_x = torch.empty_like(x)
    b12x_ar_out = torch.empty_like(x)
    b12x_pair_ar_out = torch.empty_like(x)
    mhc_out = torch.empty_like(residual)
    nccl_pair_out = torch.empty_like(residual)
    b12x_pair_out = torch.empty_like(residual)
    fused_pair_out = torch.empty_like(residual)

    runtime = PCIeOneshotAllReduce.from_exchange_group(
        exchange_group=exchange_group,
        device=device,
        eager_buffer_bytes=eager_buffer_bytes,
        max_size=max_size_bytes,
    )

    def nccl_ar():
        nccl_x.copy_(x)
        dist.all_reduce(nccl_x, group=nccl_group)

    def b12x_ar():
        runtime.all_reduce(x, out=b12x_ar_out)

    def mhc_post_only():
        mhc_post_tilelang(comb, residual, post, nccl_x, mhc_out, hc, hidden)

    def nccl_pair():
        nccl_pair_x.copy_(x)
        dist.all_reduce(nccl_pair_x, group=nccl_group)
        mhc_post_tilelang(comb, residual, post, nccl_pair_x, nccl_pair_out, hc, hidden)

    def b12x_pair():
        runtime.all_reduce(x, out=b12x_pair_ar_out)
        mhc_post_tilelang(comb, residual, post, b12x_pair_ar_out, b12x_pair_out, hc, hidden)

    def fused_pair():
        runtime.all_reduce_mhc_post(x, residual, post, comb, out=fused_pair_out)

    nccl_ar()
    b12x_ar()
    mhc_post_only()
    nccl_pair()
    b12x_pair()
    fused_pair()
    torch.cuda.synchronize(device)
    b12x_diff = b12x_pair_out.float() - nccl_pair_out.float()
    fused_diff = fused_pair_out.float() - nccl_pair_out.float()
    b12x_max_abs = _max_rank_tensor(b12x_diff)
    b12x_mean_abs = _mean_rank_tensor(b12x_diff)
    fused_max_abs = _max_rank_tensor(fused_diff)
    fused_mean_abs = _mean_rank_tensor(fused_diff)

    nccl_ar_us = _time(mode, nccl_ar, iters, warmup, device)
    b12x_ar_us = _time(mode, b12x_ar, iters, warmup, device, runtime=runtime)
    mhc_post_us = _time(mode, mhc_post_only, iters, warmup, device)
    nccl_pair_us = _time(mode, nccl_pair, iters, warmup, device)
    b12x_pair_us = _time(mode, b12x_pair, iters, warmup, device, runtime=runtime)
    fused_pair_us = _time(mode, fused_pair, iters, warmup, device, runtime=runtime)

    return Result(
        tokens=tokens,
        mode=mode,
        nccl_ar_us=nccl_ar_us,
        b12x_ar_us=b12x_ar_us,
        mhc_post_us=mhc_post_us,
        nccl_pair_us=nccl_pair_us,
        b12x_pair_us=b12x_pair_us,
        fused_pair_us=fused_pair_us,
        b12x_pair_speedup_vs_nccl_pair=nccl_pair_us / b12x_pair_us,
        b12x_ar_speedup_vs_nccl_ar=nccl_ar_us / b12x_ar_us,
        fused_speedup_vs_b12x_pair=b12x_pair_us / fused_pair_us,
        fused_speedup_vs_nccl_pair=nccl_pair_us / fused_pair_us,
        max_abs_b12x_vs_nccl=b12x_max_abs,
        mean_abs_b12x_vs_nccl=b12x_mean_abs,
        max_abs_fused_vs_nccl=fused_max_abs,
        mean_abs_fused_vs_nccl=fused_mean_abs,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="1,4,5,8,16,32")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--hc", type=int, default=4)
    parser.add_argument("--mode", choices=("eager", "graph"), default="graph")
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument(
        "--eager-buffer-mb",
        type=int,
        default=1,
        help="Per-rank eager IPC buffer size used by the B12X runtime.",
    )
    parser.add_argument(
        "--max-size-mb",
        type=int,
        default=1,
        help="Largest input tensor size accepted by the B12X runtime.",
    )
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    local_rank = _local_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group("nccl")
    world_size = dist.get_world_size()
    if world_size != 4:
        raise RuntimeError(f"expected TP4/world_size=4, got {world_size}")
    ranks = list(range(world_size))
    exchange_group = dist.new_group(ranks=ranks, backend="gloo")
    nccl_group = dist.group.WORLD

    results = [
        bench_one(
            tokens,
            hidden=args.hidden,
            hc=args.hc,
            mode=args.mode,
            iters=args.iters,
            warmup=args.warmup,
            eager_buffer_bytes=args.eager_buffer_mb * 1024 * 1024,
            max_size_bytes=args.max_size_mb * 1024 * 1024,
            device=device,
            exchange_group=exchange_group,
            nccl_group=nccl_group,
        )
        for tokens in _parse_tokens(args.tokens)
    ]

    if dist.get_rank() == 0:
        payload = [asdict(result) for result in results]
        print(json.dumps(payload, indent=2), flush=True)
        if args.output_json:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
