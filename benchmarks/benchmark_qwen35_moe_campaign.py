#!/usr/bin/env python3
"""Paired Qwen3.5 MoE campaign harness.

This is the fixed-shape harness for candidate dynamic-MoE work. It is written
before implementation so every candidate has the same contract:

- fixed seeds and fixture IDs
- current B12X path vs candidate path in one process
- eager and CUDA graph replay timing
- CUDA events with warmup and p50/p95
- numerical gate before speed promotion

Candidate implementations should be wired behind an explicit B12X runtime flag
or function switch. Until such a switch exists, this harness records the same
implementation for both labels and should be used only as the scaffold.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from benchmarks.benchmark_moe import (
    MODEL_PROFILES,
    build_model_spec,
    load_expert_weights,
    resolve_model_path,
)
from b12x.integration.tp_moe import (
    B12XFP4ExpertWeights,
    B12XTopKRouting,
    TPMoEWorkspacePool,
    b12x_moe_fp4,
    clear_tp_moe_caches,
)


MUTATION_ENV_NAMES = (
    "B12X_DYNAMIC_MOE_OCCUPANCY",
    "B12X_DYNAMIC_MOE_LOAD_REGS",
    "B12X_DYNAMIC_MOE_MMA_REGS",
    "B12X_DYNAMIC_MOE_AB_STAGE",
    "B12X_DYNAMIC_MOE_ROUTE_ROW_CACHE",
    "B12X_DYNAMIC_MOE_VEC_SCATTER",
    "B12X_DYNAMIC_MOE_EXTERNAL_OUTPUT_CLEAR",
    "B12X_DYNAMIC_MOE_FIRST_WRITER_SCATTER",
    "B12X_DYNAMIC_MOE_SCATTER_META_CACHE",
    "B12X_DYNAMIC_MOE_DISABLE_EARLY_PUBLISH",
    "B12X_DYNAMIC_MOE_PRESEEDED_COUNTS",
    "B12X_DYNAMIC_MOE_PRESEEDED_TILE_BASE",
    "B12X_DYNAMIC_MOE_TASK_SLICE_CHUNK",
    "B12X_DYNAMIC_MOE_RESIDENT_MULTIPLIER",
    "B12X_DYNAMIC_MOE_ALLOW_RESIDENT_MULTIPLIER",
    "B12X_DYNAMIC_MAX_ACTIVE_CLUSTERS",
    "B12X_LEVEL10_MAX_ACTIVE_CLUSTERS",
    "B12X_DYNAMIC_ENABLE_MULTICTA",
    "B12X_LEVEL10_ENABLE_MULTICTA",
)

LEDGER_FIELDS = (
    "experiment_id",
    "parent_commit",
    "mutation_summary",
    "seed",
    "fixture_id",
    "gates_passed",
    "gates_failed",
    "cosine",
    "max_abs",
    "max_rel",
    "eager_us",
    "graph_us",
    "prefill_tps",
    "decode_tps",
    "accept_len",
    "status",
    "reason",
)


@dataclass(frozen=True)
class Timing:
    median_us: float
    p95_us: float
    samples_us: list[float]


@dataclass(frozen=True)
class Numeric:
    cosine: float
    max_abs: float
    max_rel: float
    passed: bool


@dataclass(frozen=True)
class Row:
    fixture_id: str
    label: str
    tokens: int
    seed: int
    eager: Timing
    graph: Timing | None
    numeric: Numeric
    status: str
    reason: str
    env: dict[str, str]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return float(ordered[idx])


def time_cuda(fn: Callable[[], None], *, warmup: int, iters: int) -> Timing:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end) * 1000.0))
    return Timing(
        median_us=float(statistics.median(samples)),
        p95_us=percentile(samples, 95.0),
        samples_us=samples,
    )


def parse_env_assignments(values: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"expected KEY=VALUE env assignment, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"empty env key in assignment {item!r}")
        env[key] = value
    return env


@contextmanager
def patched_env(env: dict[str, str], *, reset_mutation_keys: bool = False):
    keys = set(env)
    if reset_mutation_keys:
        keys.update(MUTATION_ENV_NAMES)
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            if key in env:
                os.environ[key] = env[key]
            else:
                os.environ.pop(key, None)
        clear_tp_moe_caches()
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        clear_tp_moe_caches()


def cosine_and_error(actual: torch.Tensor, expected: torch.Tensor) -> Numeric:
    a = actual.float().flatten()
    e = expected.float().flatten()
    cosine = float(torch.nn.functional.cosine_similarity(a, e, dim=0).item())
    delta = (a - e).abs()
    rel_mask = e.abs() >= 1e-3
    rel = delta[rel_mask] / e[rel_mask].abs().clamp_min(1e-6)
    max_abs = float(delta.max().item())
    max_rel = float(rel.max().item()) if rel.numel() else 0.0
    passed = cosine >= 0.999 and max_abs <= 0.25 and max_rel <= 0.10
    return Numeric(cosine=cosine, max_abs=max_abs, max_rel=max_rel, passed=passed)


def make_routing(tokens: int, top_k: int, num_experts: int, device: torch.device, seed: int) -> B12XTopKRouting:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 17)
    topk_ids = torch.randint(
        low=0,
        high=num_experts,
        size=(tokens, top_k),
        device=device,
        generator=gen,
        dtype=torch.int32,
    )
    weights = torch.rand((tokens, top_k), device=device, generator=gen, dtype=torch.float32)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return B12XTopKRouting(topk_weights=weights, topk_ids=topk_ids)


def make_experts(weights) -> B12XFP4ExpertWeights:
    return B12XFP4ExpertWeights(
        a1_gscale=weights.w13_input_scale_quant,
        w1_fp4=weights.w13_weight,
        w1_blockscale=weights.w13_blockscale_swizzled,
        w1_alphas=weights.g1_alphas_per_expert,
        a2_gscale=weights.w2_input_scale_quant,
        w2_fp4=weights.w2_weight,
        w2_blockscale=weights.w2_blockscale_swizzled,
        w2_alphas=weights.g2_alphas_per_expert,
    )


def run_one(
    *,
    label: str,
    hidden: torch.Tensor,
    experts: B12XFP4ExpertWeights,
    routing: B12XTopKRouting,
    env: dict[str, str],
    warmup: int,
    iters: int,
    graph: bool,
) -> tuple[torch.Tensor, Timing, Timing | None]:
    with patched_env(env, reset_mutation_keys=label == "baseline"):
        workspace = TPMoEWorkspacePool()
        output = torch.empty_like(hidden)

        def op() -> None:
            b12x_moe_fp4(
                hidden,
                experts.a1_gscale,
                experts.w1_fp4,
                experts.w1_blockscale,
                experts.w1_alphas,
                experts.a2_gscale,
                experts.w2_fp4,
                experts.w2_blockscale,
                experts.w2_alphas,
                routing.topk_weights,
                routing.topk_ids,
                workspace=workspace,
                output=output,
                input_scales_are_reciprocal=True,
                input_scales_static=True,
                fast_math=True,
                activation="silu",
            )

        eager_timing = time_cuda(op, warmup=warmup, iters=iters)
        op()
        torch.cuda.synchronize()
        final = output.clone()

        graph_timing: Timing | None = None
        if graph:
            static_hidden = hidden.clone()
            static_output = torch.empty_like(hidden)
            graph_workspace = TPMoEWorkspacePool()

            def graph_op() -> None:
                b12x_moe_fp4(
                    static_hidden,
                    experts.a1_gscale,
                    experts.w1_fp4,
                    experts.w1_blockscale,
                    experts.w1_alphas,
                    experts.a2_gscale,
                    experts.w2_fp4,
                    experts.w2_blockscale,
                    experts.w2_alphas,
                    routing.topk_weights,
                    routing.topk_ids,
                    workspace=graph_workspace,
                    output=static_output,
                    input_scales_are_reciprocal=True,
                    input_scales_static=True,
                    fast_math=True,
                    activation="silu",
                )

            for _ in range(warmup):
                graph_op()
            torch.cuda.synchronize()
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph):
                graph_op()
            graph_timing = time_cuda(cuda_graph.replay, warmup=warmup, iters=iters)
        return final, eager_timing, graph_timing


def timing_for_ledger(timing: Timing | None) -> str:
    if timing is None:
        return ""
    return f"{timing.median_us:.3f}"


def append_ledger(
    path: Path,
    *,
    experiment_id: str,
    parent_commit: str,
    mutation_summary: str,
    seed: int,
    rows: list[Row],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS, delimiter="\t")
        if not exists:
            writer.writeheader()
        for row in rows:
            if row.label == "baseline":
                continue
            gates_passed = []
            gates_failed = []
            if row.numeric.passed:
                gates_passed.append("numeric")
            else:
                gates_failed.append("numeric")
            if row.eager.median_us < math.inf:
                gates_passed.append("eager_timing")
            if row.graph is not None:
                gates_passed.append("graph_timing")
            if row.status == "keep":
                gates_passed.append("speed")
            else:
                gates_failed.append("speed")
            writer.writerow(
                {
                    "experiment_id": experiment_id,
                    "parent_commit": parent_commit,
                    "mutation_summary": mutation_summary,
                    "seed": seed,
                    "fixture_id": row.fixture_id,
                    "gates_passed": ",".join(gates_passed),
                    "gates_failed": ",".join(gates_failed),
                    "cosine": f"{row.numeric.cosine:.8f}",
                    "max_abs": f"{row.numeric.max_abs:.8f}",
                    "max_rel": f"{row.numeric.max_rel:.8f}",
                    "eager_us": timing_for_ledger(row.eager),
                    "graph_us": timing_for_ledger(row.graph),
                    "prefill_tps": "",
                    "decode_tps": "",
                    "accept_len": "",
                    "status": row.status,
                    "reason": row.reason,
                }
            )


def candidate_is_faster(
    baseline_eager: Timing,
    candidate_eager: Timing,
    baseline_graph: Timing | None,
    candidate_graph: Timing | None,
) -> bool:
    eager_faster = candidate_eager.median_us < baseline_eager.median_us
    if baseline_graph is None and candidate_graph is None:
        return eager_faster
    if baseline_graph is None or candidate_graph is None:
        return False
    return eager_faster and candidate_graph.median_us < baseline_graph.median_us


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--profile", default="qwen397b", choices=sorted(MODEL_PROFILES))
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", default="8192,16384,32768")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--experiment-id")
    parser.add_argument("--parent-commit", default=os.environ.get("B12X_MOE_PARENT_COMMIT", "unknown"))
    parser.add_argument("--mutation-summary", default="")
    parser.add_argument(
        "--candidate-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="candidate-only environment assignment; repeat for multiple knobs",
    )
    parser.add_argument(
        "--baseline-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="baseline-only environment assignment for comparing against an accepted parent",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the MoE campaign harness")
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
    experts = make_experts(weights)
    device = torch.device("cuda")
    rows: list[Row] = []
    candidate_env = parse_env_assignments(args.candidate_env)
    baseline_env = parse_env_assignments(args.baseline_env)
    experiment_id = args.experiment_id
    if not experiment_id:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        experiment_id = f"qwen35_moe_{stamp}"
    mutation_summary = args.mutation_summary
    if not mutation_summary:
        mutation_summary = ",".join(f"{key}={value}" for key, value in sorted(candidate_env.items()))
        if not mutation_summary:
            mutation_summary = "candidate equals baseline scaffold"

    for tokens in [int(part) for part in args.tokens.split(",") if part.strip()]:
        fixture_id = f"qwen35_moe_tokens{tokens}_hidden{spec.hidden_size}_e{spec.num_experts}_topk{spec.top_k}_seed{args.seed}"
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed + tokens)
        hidden = torch.randn((tokens, spec.hidden_size), device=device, dtype=torch.float32, generator=gen).to(torch.bfloat16)
        routing = make_routing(tokens, spec.top_k, spec.num_experts, device, args.seed)

        baseline, baseline_eager, baseline_graph = run_one(
            label="baseline",
            hidden=hidden,
            experts=experts,
            routing=routing,
            env=baseline_env,
            warmup=args.warmup,
            iters=args.iters,
            graph=args.graph,
        )
        candidate, candidate_eager, candidate_graph = run_one(
            label=os.environ.get("B12X_MOE_CAMPAIGN_LABEL", "candidate"),
            hidden=hidden,
            experts=experts,
            routing=routing,
            env=candidate_env,
            warmup=args.warmup,
            iters=args.iters,
            graph=args.graph,
        )
        numeric = cosine_and_error(candidate, baseline)
        speed_passed = candidate_is_faster(
            baseline_eager,
            candidate_eager,
            baseline_graph,
            candidate_graph,
        )
        status = "keep" if numeric.passed and speed_passed else "discard"
        if not numeric.passed:
            reason = "failed numerical gate"
        elif not speed_passed:
            reason = "passed numerics but did not beat baseline timing"
        else:
            reason = "passed numerics and paired timing gate"
        rows.append(Row(fixture_id, "baseline", tokens, args.seed, baseline_eager, baseline_graph, Numeric(1.0, 0.0, 0.0, True), "keep", "reference fixture", {}))
        rows.append(Row(fixture_id, "candidate", tokens, args.seed, candidate_eager, candidate_graph, numeric, status, reason, candidate_env))

    record = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_path": str(model_path),
        "profile": args.profile,
        "layer": args.layer,
        "experiment_id": experiment_id,
        "parent_commit": args.parent_commit,
        "mutation_summary": mutation_summary,
        "baseline_env": baseline_env,
        "candidate_env": candidate_env,
        "rows": [asdict(row) for row in rows],
    }
    text = json.dumps(record, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    else:
        print(text)
    if args.ledger:
        append_ledger(
            args.ledger,
            experiment_id=experiment_id,
            parent_commit=args.parent_commit,
            mutation_summary=mutation_summary,
            seed=args.seed,
            rows=rows,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
