"""DSv4 current-shape expert-grouped SiLU MoE stepping-stone.

This module is intentionally a microbench/debug surface, not serving
integration.  It adapts the useful part of the old M2 prototype to the current
live DSv4 TP4 contract:

* M in {16, 32}
* topk = 6
* K = 4096
* N_tp = 512
* E = 256

The implementation keeps real expert groups: routed rows are packed under
their weight expert, then FC1 and FC2 dequantize each expert's W13/W2 once and
reuse that weight for all rows routed to the expert.  The compute is a
correctness-first Torch reference so the benchmark can measure the schedule
shape and quantify the gap to the current compact-static ``b12x_moe_fp4`` path
without touching production dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from b12x.cute.fp4 import fp4_quantize_values_torch
from b12x.moe.fused.reference import (
    _apply_block_scales,
    _dequant_fp4,
    _make_fp4_lut,
    unswizzle_block_scale,
)


DSV4_CURRENT_TOKENS = (16, 32)
DSV4_CURRENT_TOPK = 6
DSV4_CURRENT_K = 4096
DSV4_CURRENT_N_TP = 512
DSV4_CURRENT_EXPERTS = 256
NVFP4_BLOCK_SIZE = 16


@dataclass(frozen=True)
class DSV4CurrentShape:
    tokens: int
    topk: int = DSV4_CURRENT_TOPK
    hidden: int = DSV4_CURRENT_K
    intermediate_tp: int = DSV4_CURRENT_N_TP
    experts: int = DSV4_CURRENT_EXPERTS

    @property
    def routed_rows(self) -> int:
        return self.tokens * self.topk


@dataclass
class GroupedRoutePlan:
    """Expert-grouped routed-row metadata for the current DSv4 shape."""

    row_counts: torch.Tensor
    weight_expert_ids: torch.Tensor
    token_map: torch.Tensor
    token_weights: torch.Tensor
    active_expert_count: int
    max_rows: int

    @property
    def active_experts(self) -> torch.Tensor:
        return torch.nonzero(self.row_counts > 0, as_tuple=False).flatten()


@dataclass
class GroupedFc1Output:
    gate: torch.Tensor
    up: torch.Tensor


@dataclass(frozen=True)
class OutputMetrics:
    max_abs: float
    mean_abs: float
    rmse: float
    cosine: float
    ref_norm: float
    candidate_norm: float
    finite: bool


def validate_current_shape(
    *,
    a: torch.Tensor,
    w1_fp4: torch.Tensor,
    w2_fp4: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> DSV4CurrentShape:
    if a.ndim != 2:
        raise ValueError(f"expected a rank-2 activation tensor, got {tuple(a.shape)}")
    tokens, hidden = a.shape
    if tokens not in DSV4_CURRENT_TOKENS:
        raise ValueError(f"expected M in {DSV4_CURRENT_TOKENS}, got {tokens}")
    if hidden != DSV4_CURRENT_K:
        raise ValueError(f"expected K={DSV4_CURRENT_K}, got {hidden}")
    if topk_ids.shape != (tokens, DSV4_CURRENT_TOPK):
        raise ValueError(
            f"expected topk_ids shape {(tokens, DSV4_CURRENT_TOPK)}, got {tuple(topk_ids.shape)}"
        )
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            f"expected topk_weights shape {tuple(topk_ids.shape)}, got {tuple(topk_weights.shape)}"
        )
    if w1_fp4.shape != (
        DSV4_CURRENT_EXPERTS,
        2 * DSV4_CURRENT_N_TP,
        DSV4_CURRENT_K // 2,
    ):
        raise ValueError(f"unexpected w1_fp4 shape {tuple(w1_fp4.shape)}")
    if w2_fp4.shape != (
        DSV4_CURRENT_EXPERTS,
        DSV4_CURRENT_K,
        DSV4_CURRENT_N_TP // 2,
    ):
        raise ValueError(f"unexpected w2_fp4 shape {tuple(w2_fp4.shape)}")
    return DSV4CurrentShape(tokens=tokens)


def make_grouped_route_plan(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    experts: int = DSV4_CURRENT_EXPERTS,
    max_rows: int | None = None,
) -> GroupedRoutePlan:
    """Build real expert groups for routed rows.

    This is deliberately simple and inspectable.  The benchmark includes the
    wall-time cost of this CPU-assisted pack stage so it cannot be mistaken for
    a production CUDA implementation.
    """

    if topk_ids.ndim != 2:
        raise ValueError(f"expected rank-2 topk_ids, got {tuple(topk_ids.shape)}")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            f"expected topk_weights shape {tuple(topk_ids.shape)}, got {tuple(topk_weights.shape)}"
        )
    tokens, topk = topk_ids.shape
    total_pairs = tokens * topk
    max_rows = int(max_rows if max_rows is not None else total_pairs)
    device = topk_ids.device

    row_counts = torch.zeros((experts,), dtype=torch.int32, device=device)
    token_map = torch.full((experts, max_rows), -1, dtype=torch.int32, device=device)
    token_weights = torch.zeros((experts, max_rows), dtype=torch.float32, device=device)
    weight_expert_ids = torch.arange(experts, dtype=torch.int32, device=device)

    ids_cpu = topk_ids.detach().to("cpu", dtype=torch.int64).reshape(-1)
    weights_cpu = topk_weights.detach().to("cpu", dtype=torch.float32).reshape(-1)
    counts = [0 for _ in range(experts)]
    token_map_cpu = torch.full((experts, max_rows), -1, dtype=torch.int32)
    token_weights_cpu = torch.zeros((experts, max_rows), dtype=torch.float32)
    for pair_idx, expert_idx_t in enumerate(ids_cpu):
        expert_idx = int(expert_idx_t)
        if expert_idx < 0 or expert_idx >= experts:
            raise ValueError(f"topk expert id {expert_idx} outside [0, {experts})")
        row = counts[expert_idx]
        if row >= max_rows:
            raise ValueError(f"expert {expert_idx} exceeded max_rows={max_rows}")
        counts[expert_idx] += 1
        token_map_cpu[expert_idx, row] = pair_idx // topk
        token_weights_cpu[expert_idx, row] = weights_cpu[pair_idx]

    row_counts.copy_(torch.tensor(counts, dtype=torch.int32, device=device))
    token_map.copy_(token_map_cpu.to(device=device, non_blocking=True))
    token_weights.copy_(token_weights_cpu.to(device=device, non_blocking=True))
    return GroupedRoutePlan(
        row_counts=row_counts,
        weight_expert_ids=weight_expert_ids,
        token_map=token_map,
        token_weights=token_weights,
        active_expert_count=experts,
        max_rows=max_rows,
    )


def _scale_value(scale: torch.Tensor, expert_idx: int) -> float:
    if scale.numel() == 1:
        return float(scale.item())
    return float(scale[expert_idx].item())


def _quantize_rows_to_fp4_dequant(
    values_f32: torch.Tensor,
    *,
    reciprocal_global_scale: float,
) -> torch.Tensor:
    if values_f32.ndim != 2:
        raise ValueError(f"expected rank-2 rows, got {tuple(values_f32.shape)}")
    rows, cols = values_f32.shape
    if rows == 0:
        return values_f32
    if cols % NVFP4_BLOCK_SIZE != 0:
        raise ValueError(f"cols must be divisible by {NVFP4_BLOCK_SIZE}, got {cols}")
    blocks = values_f32.reshape(rows, cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    block_max = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (block_max * reciprocal_global_scale / 6.0).clamp(
        max=float(torch.finfo(torch.float8_e4m3fn).max)
    )
    scale_e4m3 = scale.to(torch.float8_e4m3fn).to(torch.float32)
    denom = (scale_e4m3 / reciprocal_global_scale).clamp(min=1e-30)
    quant = fp4_quantize_values_torch(blocks / denom)
    return (quant * scale_e4m3).reshape(rows, cols)


def _dequant_w1_expert(
    w1_fp4_e: torch.Tensor,
    w1_blockscale_e: torch.Tensor,
    fp4_lut: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = unswizzle_block_scale(
        w1_blockscale_e,
        2 * DSV4_CURRENT_N_TP,
        DSV4_CURRENT_K // NVFP4_BLOCK_SIZE,
    )
    raw = _dequant_fp4(
        w1_fp4_e,
        2 * DSV4_CURRENT_N_TP,
        DSV4_CURRENT_K,
        fp4_lut,
    )
    dequant = _apply_block_scales(
        raw,
        scale,
        2 * DSV4_CURRENT_N_TP,
        DSV4_CURRENT_K,
        block_size=NVFP4_BLOCK_SIZE,
    )
    up = dequant[:DSV4_CURRENT_N_TP]
    gate = dequant[DSV4_CURRENT_N_TP:]
    return gate, up


def _dequant_w2_expert(
    w2_fp4_e: torch.Tensor,
    w2_blockscale_e: torch.Tensor,
    fp4_lut: torch.Tensor,
) -> torch.Tensor:
    scale = unswizzle_block_scale(
        w2_blockscale_e,
        DSV4_CURRENT_K,
        DSV4_CURRENT_N_TP // NVFP4_BLOCK_SIZE,
    )
    raw = _dequant_fp4(w2_fp4_e, DSV4_CURRENT_K, DSV4_CURRENT_N_TP, fp4_lut)
    return _apply_block_scales(
        raw,
        scale,
        DSV4_CURRENT_K,
        DSV4_CURRENT_N_TP,
        block_size=NVFP4_BLOCK_SIZE,
    )


def iter_active_experts(plan: GroupedRoutePlan) -> Iterable[int]:
    active = plan.active_experts.detach().to("cpu", dtype=torch.int64)
    for expert_idx in active.tolist():
        yield int(expert_idx)


@torch._dynamo.disable
def grouped_fc1_current_reference(
    *,
    a: torch.Tensor,
    a1_gscale: torch.Tensor,
    w1_fp4: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w1_alphas: torch.Tensor,
    plan: GroupedRoutePlan,
) -> GroupedFc1Output:
    """Compute grouped FC1 gate/up while reusing W13 once per active expert."""

    gate_out = torch.zeros(
        (DSV4_CURRENT_EXPERTS, plan.max_rows, DSV4_CURRENT_N_TP),
        dtype=torch.bfloat16,
        device=a.device,
    )
    up_out = torch.zeros_like(gate_out)
    fp4_lut = _make_fp4_lut(a.device)
    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for expert_idx in iter_active_experts(plan):
            rows = int(plan.row_counts[expert_idx].item())
            if rows <= 0:
                continue
            tokens = plan.token_map[expert_idx, :rows].to(torch.long)
            x = a.index_select(0, tokens).float()
            x = _quantize_rows_to_fp4_dequant(
                x,
                reciprocal_global_scale=_scale_value(a1_gscale, expert_idx),
            )
            gate_w, up_w = _dequant_w1_expert(
                w1_fp4[expert_idx],
                w1_blockscale[expert_idx],
                fp4_lut,
            )
            alpha = _scale_value(w1_alphas, expert_idx)
            gate_out[expert_idx, :rows] = (x @ gate_w.transpose(0, 1) * alpha).to(torch.bfloat16)
            up_out[expert_idx, :rows] = (x @ up_w.transpose(0, 1) * alpha).to(torch.bfloat16)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32
    return GroupedFc1Output(gate=gate_out, up=up_out)


@torch._dynamo.disable
def grouped_activation_fc2_scatter_current_reference(
    *,
    fc1: GroupedFc1Output,
    a2_gscale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w2_alphas: torch.Tensor,
    plan: GroupedRoutePlan,
    tokens: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply SiLU, requantize, run grouped FC2, and weighted scatter."""

    if output is None:
        output_f32 = torch.zeros((tokens, DSV4_CURRENT_K), dtype=torch.float32, device=w2_fp4.device)
    else:
        output.zero_()
        output_f32 = output.float()
    fp4_lut = _make_fp4_lut(w2_fp4.device)
    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for expert_idx in iter_active_experts(plan):
            rows = int(plan.row_counts[expert_idx].item())
            if rows <= 0:
                continue
            gate = fc1.gate[expert_idx, :rows].float()
            up = fc1.up[expert_idx, :rows].float()
            activated = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16).float()
            activated = _quantize_rows_to_fp4_dequant(
                activated,
                reciprocal_global_scale=_scale_value(a2_gscale, expert_idx),
            )
            w2 = _dequant_w2_expert(w2_fp4[expert_idx], w2_blockscale[expert_idx], fp4_lut)
            down = activated @ w2.transpose(0, 1)
            down = down * _scale_value(w2_alphas, expert_idx)
            tokens_e = plan.token_map[expert_idx, :rows].to(torch.long)
            route_weights = plan.token_weights[expert_idx, :rows].float().unsqueeze(1)
            output_f32.index_add_(0, tokens_e, down.float() * route_weights)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32

    result = output_f32.to(torch.bfloat16)
    if output is not None:
        output.copy_(result)
        return output
    return result


@torch._dynamo.disable
def grouped_silu_current_reference(
    *,
    a: torch.Tensor,
    a1_gscale: torch.Tensor,
    w1_fp4: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w2_alphas: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    validate_current_shape(
        a=a,
        w1_fp4=w1_fp4,
        w2_fp4=w2_fp4,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )
    plan = make_grouped_route_plan(topk_ids, topk_weights)
    fc1 = grouped_fc1_current_reference(
        a=a,
        a1_gscale=a1_gscale,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_blockscale,
        w1_alphas=w1_alphas,
        plan=plan,
    )
    return grouped_activation_fc2_scatter_current_reference(
        fc1=fc1,
        a2_gscale=a2_gscale,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_blockscale,
        w2_alphas=w2_alphas,
        plan=plan,
        tokens=a.shape[0],
        output=output,
    )


def compare_outputs(reference: torch.Tensor, candidate: torch.Tensor) -> OutputMetrics:
    ref = reference.float().reshape(-1)
    cand = candidate.float().reshape(-1)
    finite = bool(torch.isfinite(ref).all().item() and torch.isfinite(cand).all().item())
    diff = cand - ref
    ref_norm = float(ref.norm().item())
    cand_norm = float(cand.norm().item())
    if ref_norm == 0.0 and cand_norm == 0.0:
        cosine = 1.0 if float(diff.abs().max().item()) == 0.0 else 0.0
    else:
        cosine = float(torch.nn.functional.cosine_similarity(ref, cand, dim=0).item())
    return OutputMetrics(
        max_abs=float(diff.abs().max().item()),
        mean_abs=float(diff.abs().mean().item()),
        rmse=float(diff.square().mean().sqrt().item()),
        cosine=cosine,
        ref_norm=ref_norm,
        candidate_norm=cand_norm,
        finite=finite,
    )


__all__ = [
    "DSV4_CURRENT_EXPERTS",
    "DSV4_CURRENT_K",
    "DSV4_CURRENT_N_TP",
    "DSV4_CURRENT_TOKENS",
    "DSV4_CURRENT_TOPK",
    "DSV4CurrentShape",
    "GroupedFc1Output",
    "GroupedRoutePlan",
    "OutputMetrics",
    "compare_outputs",
    "grouped_activation_fc2_scatter_current_reference",
    "grouped_fc1_current_reference",
    "grouped_silu_current_reference",
    "iter_active_experts",
    "make_grouped_route_plan",
    "validate_current_shape",
]
