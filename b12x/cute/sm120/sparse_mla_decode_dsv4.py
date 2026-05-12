"""Compatibility entry point for the DSv4 sparse MLA decode patch."""

from __future__ import annotations

import os

import torch

from b12x.attention.mla.api_dsv4 import sparse_mla_decode_forward_dsv4
from b12x.cute.sm120.sparse_mla_merge import merge_two_tier_outputs_fused_inplace


def _fused_merge_enabled() -> bool:
    return os.environ.get("B12X_MLA_DSV4_FUSED_MERGE", "1") in ("1", "true", "yes", "on")


def _merge_two_tier_outputs_inplace(
    *,
    out: torch.Tensor,
    extra_out: torch.Tensor,
    main_weight: torch.Tensor,
    extra_weight: torch.Tensor,
) -> torch.Tensor:
    """Merge main/extra MLA outputs without allocating a full-size temporary.

    The long-prefill DSv4 path can produce (rows, heads, 512) outputs with
    rows > 40k and 64 heads.  A single expression such as
    ``out * a + extra_out * b`` allocates another multi-GiB tensor and can OOM
    despite both source tensors fitting.  Chunking preserves the existing
    numerical contract while keeping the peak temporary bounded.
    """
    chunk_rows = int(os.environ.get("B12X_MLA_DSV4_MERGE_CHUNK_ROWS", "1024"))
    chunk_rows = max(1, chunk_rows)
    total_rows = int(out.shape[0])
    for start in range(0, total_rows, chunk_rows):
        end = min(total_rows, start + chunk_rows)
        out_chunk = out[start:end]
        out_chunk.mul_(main_weight[start:end].unsqueeze(-1))
        out_chunk.add_(extra_out[start:end] * extra_weight[start:end].unsqueeze(-1))
    return out


def _apply_sink_inplace(
    *,
    out: torch.Tensor,
    sink_scale: torch.Tensor,
) -> torch.Tensor:
    chunk_rows = int(os.environ.get("B12X_MLA_DSV4_MERGE_CHUNK_ROWS", "1024"))
    chunk_rows = max(1, chunk_rows)
    total_rows = int(out.shape[0])
    for start in range(0, total_rows, chunk_rows):
        end = min(total_rows, start + chunk_rows)
        out[start:end].mul_(sink_scale[start:end].unsqueeze(-1))
    return out


def run_dsv4_sparse_mla_decode(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    sm_scale: float,
    v_head_dim: int,
    extra_k_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run DSv4 sparse MLA decode for the live flash_mla wrapper contract."""
    if q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"q must be (rows, 1, heads, 512), got {tuple(q.shape)}")
    if (extra_k_cache is None) != (extra_indices is None):
        raise ValueError("extra_k_cache and extra_indices must be provided together")
    q_all = q[:, 0, :, :].contiguous()
    page_table_1 = indices.reshape(indices.shape[0], -1).to(torch.int32).contiguous()
    active = topk_length
    if active is not None:
        active = active.reshape(-1).to(torch.int32).contiguous()
    out, lse = sparse_mla_decode_forward_dsv4(
        q_all=q_all,
        kv_cache=k_cache,
        page_table_1=page_table_1,
        active_token_counts=active,
        sm_scale=float(sm_scale),
        v_head_dim=int(v_head_dim),
        attn_sink=None,
        return_lse=True,
    )
    if extra_k_cache is not None:
        extra_page_table_1 = extra_indices.reshape(extra_indices.shape[0], -1).to(
            torch.int32
        ).contiguous()
        extra_active = extra_topk_length
        if extra_active is not None:
            extra_active = extra_active.reshape(-1).to(torch.int32).contiguous()
        extra_out, extra_lse = sparse_mla_decode_forward_dsv4(
            q_all=q_all,
            kv_cache=extra_k_cache,
            page_table_1=extra_page_table_1,
            active_token_counts=extra_active,
            sm_scale=float(sm_scale),
            v_head_dim=int(v_head_dim),
            attn_sink=None,
            return_lse=True,
        )
        if _fused_merge_enabled():
            out, lse = merge_two_tier_outputs_fused_inplace(
                out=out,
                extra_out=extra_out,
                lse=lse,
                extra_lse=extra_lse,
                attn_sink=attn_sink,
            )
            return out.unsqueeze(1), lse.unsqueeze(1)

        merged_lse = torch.logaddexp(lse, extra_lse)
        finite_merge = torch.isfinite(merged_lse)
        main_weight_f32 = torch.where(
            finite_merge,
            torch.exp(lse - merged_lse),
            torch.zeros_like(merged_lse),
        )
        extra_weight_f32 = torch.where(
            finite_merge,
            torch.exp(extra_lse - merged_lse),
            torch.zeros_like(merged_lse),
        )
        main_weight = main_weight_f32.to(out.dtype)
        extra_weight = extra_weight_f32.to(extra_out.dtype)
        out = _merge_two_tier_outputs_inplace(
            out=out,
            extra_out=extra_out,
            main_weight=main_weight,
            extra_weight=extra_weight,
        )
        lse = merged_lse
    if attn_sink is not None:
        sink = attn_sink[: q_all.shape[1]].to(torch.float32).unsqueeze(0)
        sink_scale = torch.sigmoid(lse - sink).to(out.dtype)
        out = _apply_sink_inplace(out=out, sink_scale=sink_scale)
        lse = torch.logaddexp(lse, sink)
    return out.unsqueeze(1), lse.unsqueeze(1)


__all__ = ["run_dsv4_sparse_mla_decode"]
