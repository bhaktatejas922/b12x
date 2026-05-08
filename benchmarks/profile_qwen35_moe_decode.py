#!/usr/bin/env python3
"""One-shot Qwen3.5 MoE decode profiler fixture.

This is intentionally narrow: it profiles the same reciprocal input-scale
contract used by the SGLang B12X path, with routing precomputed outside the
timed/profiler range.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time
from typing import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from benchmarks.benchmark_moe import (
    MODEL_PROFILES,
    build_model_spec,
    load_expert_weights,
    resolve_model_path,
)
from b12x.integration import tp_moe
from b12x.integration.tp_moe import TPMoEWorkspacePool, b12x_moe_fp4, clear_tp_moe_caches


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def _time_cuda(fn: Callable[[], None], *, warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    samples_us = [start.elapsed_time(end) * 1000.0 for start, end in zip(starts, ends, strict=True)]
    return {
        "median_us": statistics.median(samples_us),
        "p95_us": _percentile(samples_us, 0.95),
        "min_us": min(samples_us),
        "max_us": max(samples_us),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=pathlib.Path, default=None)
    parser.add_argument("--profile", choices=sorted(MODEL_PROFILES), default="qwen397b")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--profile-once", action="store_true")
    parser.add_argument("--output", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in {(12, 0), (12, 1)}:
        raise SystemExit(f"expected SM120/SM121, got sm_{major}{minor}")

    profile = MODEL_PROFILES[args.profile]
    model_path = resolve_model_path(profile, args.model_path)
    spec = build_model_spec(model_path, profile)
    weights = load_expert_weights(
        model_path,
        spec,
        layer_idx=args.layer,
        activation="silu",
        checkpoint_family=profile.checkpoint_family,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + args.tokens)
    hidden = torch.randn(
        (args.tokens, spec.hidden_size),
        device=device,
        dtype=torch.float32,
        generator=gen,
    ).to(torch.bfloat16)
    topk_ids = torch.randint(
        low=0,
        high=spec.num_experts,
        size=(args.tokens, spec.top_k),
        device=device,
        generator=gen,
        dtype=torch.int32,
    )
    topk_weights = torch.rand(
        (args.tokens, spec.top_k),
        device=device,
        dtype=torch.float32,
        generator=gen,
    )
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    clear_tp_moe_caches()
    workspace = TPMoEWorkspacePool()
    output = torch.empty_like(hidden)

    def op() -> None:
        b12x_moe_fp4(
            hidden,
            weights.w13_input_scale_quant,
            weights.w13_weight,
            weights.w13_blockscale_swizzled,
            weights.g1_alphas_per_expert,
            weights.w2_input_scale_quant,
            weights.w2_weight,
            weights.w2_blockscale_swizzled,
            weights.g2_alphas_per_expert,
            topk_weights,
            topk_ids,
            workspace=workspace,
            output=output,
            input_scales_are_reciprocal=True,
            input_scales_static=True,
            fast_math=True,
            activation="silu",
        )

    plan = tp_moe._make_workspace_plan(
        num_tokens=args.tokens,
        weight_E=weights.w13_weight.shape[0],
        k=spec.hidden_size,
        n=weights.w2_weight.shape[2] * 2,
        num_topk=spec.top_k,
        device=device,
        dtype=hidden.dtype,
        topk_ids=topk_ids,
        eager_exact_dynamic=False,
    )

    for _ in range(args.warmup):
        op()
    torch.cuda.synchronize()

    replay: Callable[[], None] | None = None
    if args.graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op()
        torch.cuda.synchronize()

        def graph_replay() -> None:
            graph.replay()

        replay = graph_replay

    profile_fn = replay if replay is not None else op
    timing: dict[str, float] | None = None
    if args.profile_once:
        cudart = torch.cuda.cudart()
        cudart.cudaProfilerStart()
        profile_fn()
        cudart.cudaProfilerStop()
        torch.cuda.synchronize()
    else:
        timing = _time_cuda(profile_fn, warmup=args.warmup, iters=args.iters)

    record = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_path": str(model_path),
        "profile": args.profile,
        "layer": args.layer,
        "tokens": args.tokens,
        "routed_rows": args.tokens * spec.top_k,
        "hidden_size": spec.hidden_size,
        "intermediate_size_tp": weights.w2_weight.shape[2] * 2,
        "num_experts": spec.num_experts,
        "top_k": spec.top_k,
        "input_scales_are_reciprocal": True,
        "input_scales_static": True,
        "fast_math": True,
        "backend_plan": {
            "implementation": plan.implementation,
            "state_E": plan.state_E,
            "max_rows": plan.max_rows,
            "max_tokens_per_launch": plan.max_tokens_per_launch,
            "dynamic_physical_tiles": plan.dynamic_physical_tiles,
            "dynamic_task_capacity": plan.dynamic_task_capacity,
        },
        "graph": bool(args.graph),
        "profile_once": bool(args.profile_once),
        "timing": timing,
    }
    text = json.dumps(record, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
