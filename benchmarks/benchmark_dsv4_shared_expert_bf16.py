#!/usr/bin/env python3
"""Paired BF16 shared-expert MLP benchmark for DSv4 Flash TP decode.

The live DSv4 Flash TP4 path keeps ``shared_experts`` in BF16.  Per rank the
local shared MLP shape is:

    x:       [M, 4096]
    gate_up: [1024, 4096]  -> [M, 1024], split into [M, 512] gate/up
    down:    [4096, 512]   -> [M, 4096] local partial output

The TP allreduce is outside this local MLP and is intentionally not measured
here.  This benchmark keeps baseline and variants in one process on identical
tensors and reports both eager and CUDA graph replay latency.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"


@dataclass
class Timing:
    samples_us: list[float]
    median_us: float
    mean_us: float
    p90_us: float
    min_us: float


@dataclass
class Correctness:
    max_abs: float
    mean_abs: float
    max_rel: float
    cosine: float
    pass_: bool


@dataclass
class CaseResult:
    m: int
    hidden: int
    intermediate_tp: int
    gate_up_out: int
    stage_eager_us: dict[str, Timing]
    stage_graph_us: dict[str, Timing]
    variant_eager_us: dict[str, Timing]
    variant_graph_us: dict[str, Timing]
    correctness: dict[str, Correctness]
    ratios_vs_baseline_graph: dict[str, float]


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
    if not values:
        return float("nan")
    if len(values) == 1:
        return float(values[0])
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(values[lo])
    frac = pos - lo
    return float(values[lo] * (1.0 - frac) + values[hi] * frac)


def _timing(samples_us: list[float]) -> Timing:
    ordered = sorted(float(x) for x in samples_us)
    return Timing(
        samples_us=ordered,
        median_us=float(statistics.median(ordered)),
        mean_us=float(statistics.fmean(ordered)),
        p90_us=_quantile(ordered, 0.9),
        min_us=float(ordered[0]),
    )


def _time_cuda(
    fn: Callable[[], torch.Tensor | None],
    *,
    samples: int,
    iters: int,
    warmup: int,
) -> Timing:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(samples):
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / float(iters))
    return _timing(times)


def _capture_graph(fn: Callable[[], torch.Tensor]) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
    for _ in range(20):
        out = fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def _time_graph(
    fn: Callable[[], torch.Tensor],
    *,
    samples: int,
    iters: int,
) -> tuple[Timing, torch.Tensor]:
    graph, out = _capture_graph(fn)
    return _time_cuda(graph.replay, samples=samples, iters=iters, warmup=10), out


def _sgl_silu_and_mul(gate_up: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    try:
        from sgl_kernel import silu_and_mul

        return silu_and_mul(gate_up, out)
    except Exception:
        mid = gate_up.shape[-1] // 2
        result = F.silu(gate_up[..., :mid]) * gate_up[..., mid:]
        if out is not None:
            out.copy_(result)
            return out
        return result


def _native_silu_and_mul(gate_up: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    mid = gate_up.shape[-1] // 2
    result = F.silu(gate_up[..., :mid]) * gate_up[..., mid:]
    if out is not None:
        out.copy_(result)
        return out
    return result


def _correctness(candidate: torch.Tensor, reference: torch.Tensor) -> Correctness:
    cand = candidate.float()
    ref = reference.float()
    diff = (cand - ref).abs()
    denom = ref.abs().clamp_min(1.0e-6)
    cosine = F.cosine_similarity(cand.flatten(), ref.flatten(), dim=0).item()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    max_rel = (diff / denom).max().item()
    return Correctness(
        max_abs=float(max_abs),
        mean_abs=float(mean_abs),
        max_rel=float(max_rel),
        cosine=float(cosine),
        pass_=bool(cosine >= 0.999 and max_abs <= 0.25),
    )


def _bench_case(
    *,
    m: int,
    hidden: int,
    intermediate_tp: int,
    samples: int,
    iters: int,
    warmup: int,
    device: torch.device,
) -> CaseResult:
    torch.manual_seed(1234 + m)
    gate_up_out = intermediate_tp * 2
    x = torch.randn((m, hidden), device=device, dtype=torch.bfloat16)
    gate_up_w = torch.randn((gate_up_out, hidden), device=device, dtype=torch.bfloat16)
    down_w = torch.randn((hidden, intermediate_tp), device=device, dtype=torch.bfloat16)

    gate_up_buf = torch.empty((m, gate_up_out), device=device, dtype=torch.bfloat16)
    act_buf = torch.empty((m, intermediate_tp), device=device, dtype=torch.bfloat16)
    out_buf = torch.empty((m, hidden), device=device, dtype=torch.bfloat16)

    def baseline() -> torch.Tensor:
        gate_up = F.linear(x, gate_up_w)
        act = _sgl_silu_and_mul(gate_up)
        return F.linear(act, down_w)

    def prealloc() -> torch.Tensor:
        torch.mm(x, gate_up_w.t(), out=gate_up_buf)
        _sgl_silu_and_mul(gate_up_buf, act_buf)
        torch.mm(act_buf, down_w.t(), out=out_buf)
        return out_buf

    def native_act() -> torch.Tensor:
        gate_up = F.linear(x, gate_up_w)
        act = _native_silu_and_mul(gate_up)
        return F.linear(act, down_w)

    def stage_gate_up() -> torch.Tensor:
        torch.mm(x, gate_up_w.t(), out=gate_up_buf)
        return gate_up_buf

    def stage_act() -> torch.Tensor:
        _sgl_silu_and_mul(gate_up_buf, act_buf)
        return act_buf

    def stage_down() -> torch.Tensor:
        torch.mm(act_buf, down_w.t(), out=out_buf)
        return out_buf

    stage_gate_up()
    stage_act()
    stage_down()
    torch.cuda.synchronize()

    stage_fns = {
        "gate_up_mm": stage_gate_up,
        "silu_and_mul": stage_act,
        "down_mm": stage_down,
    }
    variant_fns = {
        "baseline_sglang": baseline,
        "prealloc_out": prealloc,
        "native_act": native_act,
    }

    stage_eager: dict[str, Timing] = {}
    stage_graph: dict[str, Timing] = {}
    for name, fn in stage_fns.items():
        stage_eager[name] = _time_cuda(fn, samples=samples, iters=iters, warmup=warmup)
        stage_graph[name], _ = _time_graph(fn, samples=samples, iters=iters)

    variant_eager: dict[str, Timing] = {}
    variant_graph: dict[str, Timing] = {}
    graph_outputs: dict[str, torch.Tensor] = {}
    for name, fn in variant_fns.items():
        variant_eager[name] = _time_cuda(fn, samples=samples, iters=iters, warmup=warmup)
        variant_graph[name], out = _time_graph(fn, samples=samples, iters=iters)
        graph_outputs[name] = out.detach().clone()

    reference = graph_outputs["baseline_sglang"]
    correctness = {
        name: _correctness(out, reference)
        for name, out in graph_outputs.items()
        if name != "baseline_sglang"
    }

    base_us = variant_graph["baseline_sglang"].median_us
    ratios = {
        name: timing.median_us / base_us
        for name, timing in variant_graph.items()
        if name != "baseline_sglang"
    }

    return CaseResult(
        m=m,
        hidden=hidden,
        intermediate_tp=intermediate_tp,
        gate_up_out=gate_up_out,
        stage_eager_us=stage_eager,
        stage_graph_us=stage_graph,
        variant_eager_us=variant_eager,
        variant_graph_us=variant_graph,
        correctness=correctness,
        ratios_vs_baseline_graph=ratios,
    )


def _json_default(value):
    if isinstance(value, (Timing, Correctness, CaseResult)):
        return asdict(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m-values", default="1,2,4,5,6,8,14,15,16,32,64")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=2048)
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    intermediate_tp = args.intermediate // args.tp_size
    if args.intermediate % args.tp_size != 0:
        raise ValueError("--intermediate must be divisible by --tp-size")

    cases: list[CaseResult] = []
    for m in _parse_ints(args.m_values):
        result = _bench_case(
            m=m,
            hidden=args.hidden,
            intermediate_tp=intermediate_tp,
            samples=args.samples,
            iters=args.iters,
            warmup=args.warmup,
            device=device,
        )
        cases.append(result)
        base = result.variant_graph_us["baseline_sglang"].median_us
        prealloc = result.variant_graph_us["prealloc_out"].median_us
        native = result.variant_graph_us["native_act"].median_us
        print(
            f"M={m:4d} graph baseline={base:8.3f}us "
            f"prealloc={prealloc:8.3f}us ({prealloc / base:5.3f}x) "
            f"native_act={native:8.3f}us ({native / base:5.3f}x)",
            flush=True,
        )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    output = args.output_json
    if output is None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output = RESULTS_DIR / f"dsv4_shared_expert_bf16_tp{args.tp_size}_{stamp}.json"

    payload = {
        "benchmark": "dsv4_shared_expert_bf16",
        "timestamp": stamp,
        "cwd": os.getcwd(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device),
        "capability": torch.cuda.get_device_capability(device),
        "shape_contract": {
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "tp_size": args.tp_size,
            "intermediate_tp": intermediate_tp,
            "gate_up_out_per_rank": intermediate_tp * 2,
            "down_out_per_rank": args.hidden,
            "allreduce_included": False,
        },
        "samples": args.samples,
        "iters": args.iters,
        "warmup": args.warmup,
        "cases": cases,
    }
    output.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
