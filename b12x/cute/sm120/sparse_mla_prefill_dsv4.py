"""Compatibility entry point for the DSv4 sparse MLA prefill prototype."""

from __future__ import annotations

import torch

from b12x.attention.mla.api_dsv4_prefill import (
    sparse_mla_prefill_pair_intersection_forward_dsv4,
    sparse_mla_prefill_pair_reuse_forward_dsv4,
    sparse_mla_prefill_rows4_union_forward_dsv4,
)


def run_dsv4_sparse_mla_prefill_pair_reuse(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Q_TILE=2 prefill for the live flash_mla tensor layout.

    Requires adjacent row pairs to share identical sparse indices and active
    lengths.  Extra tier and attention sink are intentionally unsupported in
    this prototype.
    """

    if q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"q must be (rows, 1, heads, 512), got {tuple(q.shape)}")
    q_all = q[:, 0, :, :].contiguous()
    page_table_1 = indices.reshape(indices.shape[0], -1).to(torch.int32).contiguous()
    active = topk_length.reshape(-1).to(torch.int32).contiguous()
    out, lse = sparse_mla_prefill_pair_reuse_forward_dsv4(
        q_all=q_all,
        kv_cache=k_cache,
        page_table_1=page_table_1,
        active_token_counts=active,
        sm_scale=float(sm_scale),
        v_head_dim=int(v_head_dim),
        return_lse=True,
    )
    return out.unsqueeze(1), lse.unsqueeze(1)


def run_dsv4_sparse_mla_prefill_pair_intersection(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact Q_TILE=2 common/residual prefill for the live tensor layout."""

    if q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"q must be (rows, 1, heads, 512), got {tuple(q.shape)}")
    q_all = q[:, 0, :, :].contiguous()
    page_table_1 = indices.reshape(indices.shape[0], -1).to(torch.int32).contiguous()
    active = topk_length.reshape(-1).to(torch.int32).contiguous()
    out, lse = sparse_mla_prefill_pair_intersection_forward_dsv4(
        q_all=q_all,
        kv_cache=k_cache,
        page_table_1=page_table_1,
        active_token_counts=active,
        sm_scale=float(sm_scale),
        v_head_dim=int(v_head_dim),
        return_lse=True,
    )
    return out.unsqueeze(1), lse.unsqueeze(1)


def run_dsv4_sparse_mla_prefill_rows4_union(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink: torch.Tensor | None,
    sm_scale: float,
    v_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact rows4-heads16 union prefill for the live tensor layout."""

    if q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"q must be (rows, 1, heads, 512), got {tuple(q.shape)}")
    q_all = q[:, 0, :, :].contiguous()
    page_table_1 = indices.reshape(indices.shape[0], -1).to(torch.int32).contiguous()
    active = topk_length.reshape(-1).to(torch.int32).contiguous()
    out, lse = sparse_mla_prefill_rows4_union_forward_dsv4(
        q_all=q_all,
        kv_cache=k_cache,
        page_table_1=page_table_1,
        active_token_counts=active,
        sm_scale=float(sm_scale),
        v_head_dim=int(v_head_dim),
        attn_sink=attn_sink,
        return_lse=True,
    )
    return out.unsqueeze(1), lse.unsqueeze(1)


__all__ = [
    "run_dsv4_sparse_mla_prefill_pair_intersection",
    "run_dsv4_sparse_mla_prefill_pair_reuse",
    "run_dsv4_sparse_mla_prefill_rows4_union",
]
