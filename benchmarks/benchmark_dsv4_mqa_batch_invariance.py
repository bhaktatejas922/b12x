#!/usr/bin/env python3
"""Check DSv4 MQA BF16 linear invariance across decode batch shapes.

The TP4 serving diagnostics can show byte-level splits when the same request is
run alone versus as the first row of a larger decode batch.  This benchmark
loads the real DSv4 layer weights and compares the exact hot MQA linears under
M=1 and M=N GEMM shapes so those byte splits can be classified before any
serving change is attempted.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from benchmarks.checkpoint_loader import IndexedSafetensorLoader


DEFAULT_MODEL = Path("/home/ubuntu/dsv4-quant/nvfp4-export")
FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


@dataclass(frozen=True)
class Metrics:
    max_abs: float
    mean_abs: float
    cosine: float
    topk_agreement: float


@dataclass(frozen=True)
class CaseResult:
    scale: float
    stage: str
    max_abs_median: float
    max_abs_max: float
    mean_abs_median: float
    cosine_min: float
    topk_agreement_min: float
    samples: list[Metrics]


def _metrics(a: torch.Tensor, b: torch.Tensor, *, topk: int) -> Metrics:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    diff = (af - bf).abs()
    k = min(int(topk), int(af.numel()))
    if k > 0:
        top_a = torch.topk(af, k=k).indices
        top_b = torch.topk(bf, k=k).indices
        agreement = len(set(top_a.tolist()) & set(top_b.tolist())) / float(k)
    else:
        agreement = 1.0
    return Metrics(
        max_abs=float(diff.max().item()),
        mean_abs=float(diff.mean().item()),
        cosine=float(F.cosine_similarity(af, bf, dim=0).item()),
        topk_agreement=float(agreement),
    )


def _summarize(scale: float, stage: str, samples: list[Metrics]) -> CaseResult:
    return CaseResult(
        scale=float(scale),
        stage=stage,
        max_abs_median=float(statistics.median(s.max_abs for s in samples)),
        max_abs_max=float(max(s.max_abs for s in samples)),
        mean_abs_median=float(statistics.median(s.mean_abs for s in samples)),
        cosine_min=float(min(s.cosine for s in samples)),
        topk_agreement_min=float(min(s.topk_agreement for s in samples)),
        samples=samples,
    )


def _rms_heads(
    x: torch.Tensor,
    *,
    local_heads: int,
    head_dim: int,
    eps: float,
) -> torch.Tensor:
    y = x.view(x.shape[0], local_heads, head_dim).float()
    scale = torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    return (y * scale).to(torch.bfloat16).reshape(x.shape[0], local_heads * head_dim)


def _quantize_q_nope_unit(q: torch.Tensor) -> torch.Tensor:
    q_nope = q[..., :448]
    q_rope = q[..., 448:]
    q_unit = q_nope.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    q_unit = q_unit.to(torch.float8_e4m3fn).to(torch.float32)
    return torch.cat((q_unit, q_rope.float()), dim=-1)


def _quantize_q_nope_pow2_scaled(q: torch.Tensor) -> torch.Tensor:
    q_nope = q[..., :448]
    q_rope = q[..., 448:]
    q_groups = q_nope.reshape(*q_nope.shape[:-1], 7, 64).float()
    scale = q_groups.abs().amax(dim=-1) / FP8_E4M3_MAX
    scale = torch.where(
        scale > 0,
        torch.pow(2.0, torch.ceil(torch.log2(scale))),
        torch.ones_like(scale),
    )
    q_scaled = (q_groups / scale.unsqueeze(-1)).clamp(
        -FP8_E4M3_MAX,
        FP8_E4M3_MAX,
    )
    q_scaled = q_scaled.to(torch.float8_e4m3fn).to(torch.float32)
    q_scaled = (q_scaled * scale.unsqueeze(-1)).reshape(*q_nope.shape)
    return torch.cat((q_scaled, q_rope.float()), dim=-1)


def _load_weight(
    loader: IndexedSafetensorLoader,
    *,
    layer: int,
    name: str,
) -> torch.Tensor:
    return loader.get_tensor(f"layers.{layer}.attn.{name}.weight").contiguous()


def _slice_wq_b(weight: torch.Tensor, *, tp_rank: int, tp_size: int) -> torch.Tensor:
    rows_per_rank = weight.shape[0] // tp_size
    start = tp_rank * rows_per_rank
    return weight[start : start + rows_per_rank].contiguous()


def _slice_wo_b(weight: torch.Tensor, *, tp_rank: int, tp_size: int) -> torch.Tensor:
    cols_per_rank = weight.shape[1] // tp_size
    start = tp_rank * cols_per_rank
    return weight[:, start : start + cols_per_rank].contiguous()


def _parse_float_list(raw: str) -> list[float]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            values.append(float(part))
    if not values:
        raise ValueError("expected at least one scale")
    return values


def run(args: argparse.Namespace) -> list[CaseResult]:
    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    loader = IndexedSafetensorLoader(args.model)
    wq_b = _slice_wq_b(
        _load_weight(loader, layer=args.layer, name="wq_b"),
        tp_rank=args.tp_rank,
        tp_size=args.tp_size,
    ).to(device)
    wo_b = _slice_wo_b(
        _load_weight(loader, layer=args.layer, name="wo_b"),
        tp_rank=args.tp_rank,
        tp_size=args.tp_size,
    ).to(device)

    results: list[CaseResult] = []
    for scale in _parse_float_list(args.scales):
        wq_raw: list[Metrics] = []
        wq_norm: list[Metrics] = []
        wob: list[Metrics] = []
        q_unit_vs_scaled: list[Metrics] = []
        for seed_offset in range(args.samples):
            torch.manual_seed(args.seed + seed_offset)
            q_lora = (
                torch.randn(
                    (args.batch, wq_b.shape[1]),
                    device=device,
                    dtype=torch.float32,
                )
                * scale
            ).to(torch.bfloat16)
            q_single = q_lora[:1].contiguous()
            wq_single = torch.mm(q_single, wq_b.t())
            wq_batch = torch.mm(q_lora, wq_b.t())[:1].contiguous()
            wq_raw.append(_metrics(wq_single, wq_batch, topk=args.topk))
            wq_norm.append(
                _metrics(
                    _rms_heads(
                        wq_single,
                        local_heads=args.local_heads,
                        head_dim=args.head_dim,
                        eps=args.eps,
                    ),
                    _rms_heads(
                        wq_batch,
                        local_heads=args.local_heads,
                        head_dim=args.head_dim,
                        eps=args.eps,
                    ),
                    topk=args.topk,
                )
            )

            wo_in = (
                torch.randn(
                    (args.batch, wo_b.shape[1]),
                    device=device,
                    dtype=torch.float32,
                )
                * scale
            ).to(torch.bfloat16)
            wo_single = torch.mm(wo_in[:1].contiguous(), wo_b.t())
            wo_batch = torch.mm(wo_in, wo_b.t())[:1].contiguous()
            wob.append(_metrics(wo_single, wo_batch, topk=args.topk))

            q_heads = (
                torch.randn(
                    (1, args.local_heads, args.head_dim),
                    device=device,
                    dtype=torch.float32,
                )
                * scale
            )
            q_unit_vs_scaled.append(
                _metrics(
                    _quantize_q_nope_unit(q_heads),
                    _quantize_q_nope_pow2_scaled(q_heads),
                    topk=args.topk,
                )
            )

        results.extend(
            [
                _summarize(scale, "wq_b_raw_m1_vs_mbatch", wq_raw),
                _summarize(scale, "wq_b_norm_m1_vs_mbatch", wq_norm),
                _summarize(scale, "wo_b_m1_vs_mbatch", wob),
                _summarize(scale, "q_nope_unit_vs_pow2_scaled_fp8", q_unit_vs_scaled),
            ]
        )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--scales", default="0.25,0.5,1.0,2.0")
    parser.add_argument("--local-heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=512)
    parser.add_argument("--eps", type=float, default=1.0e-6)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.batch < 2:
        raise ValueError("--batch must be at least 2")
    results = run(args)
    for result in results:
        print(
            "scale={:.6g} stage={} max_abs_med={:.6g} max_abs_max={:.6g} "
            "mean_abs_med={:.6g} cos_min={:.9f} topk_min={:.4f}".format(
                result.scale,
                result.stage,
                result.max_abs_median,
                result.max_abs_max,
                result.mean_abs_median,
                result.cosine_min,
                result.topk_agreement_min,
            )
        )

    payload = {
        "benchmark": "dsv4_mqa_batch_invariance",
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "rows": [asdict(result) for result in results],
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    if args.output_tsv is not None:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w", encoding="utf-8") as handle:
            handle.write(
                "scale\tstage\tmax_abs_median\tmax_abs_max\tmean_abs_median\t"
                "cosine_min\ttopk_agreement_min\n"
            )
            for result in results:
                handle.write(
                    f"{result.scale:.9g}\t{result.stage}\t"
                    f"{result.max_abs_median:.9g}\t{result.max_abs_max:.9g}\t"
                    f"{result.mean_abs_median:.9g}\t{result.cosine_min:.10f}\t"
                    f"{result.topk_agreement_min:.9g}\n"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
