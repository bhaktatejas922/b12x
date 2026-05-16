"""Compatibility entry point for the DSv4 sparse MLA prefill prototype."""

from __future__ import annotations

import torch

from b12x.attention.mla.api_dsv4_prefill import (
    sparse_mla_prefill_pair_intersection_forward_dsv4,
    sparse_mla_prefill_pair_reuse_forward_dsv4,
    sparse_mla_prefill_rows4_union_forward_dsv4,
    sparse_mla_prefill_rows4_union_two_tier_forward_dsv4,
)


def _ceil_to_rows4(rows: int) -> int:
    return ((int(rows) + 3) // 4) * 4


def _reshape_live_inputs(
    *,
    q: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    if q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"q must be (rows, 1, heads, 512), got {tuple(q.shape)}")
    rows = int(q.shape[0])
    q_all = q[:, 0, :, :].contiguous()
    page_table_1 = indices.reshape(rows, -1).to(torch.int32).contiguous()
    active = topk_length.reshape(-1).to(torch.int32).contiguous()
    if active.shape != (rows,):
        raise ValueError(f"topk_length must have {rows} entries, got {tuple(active.shape)}")
    return q_all, page_table_1, active, rows


def _pad_rows4(
    *,
    q_all: torch.Tensor,
    page_table_1: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    rows = int(q_all.shape[0])
    padded_rows = _ceil_to_rows4(rows)
    pad = padded_rows - rows
    if pad == 0:
        return q_all, page_table_1, active, rows
    q_pad = torch.zeros(
        (pad, q_all.shape[1], q_all.shape[2]),
        dtype=q_all.dtype,
        device=q_all.device,
    )
    index_pad = torch.zeros(
        (pad, page_table_1.shape[1]),
        dtype=page_table_1.dtype,
        device=page_table_1.device,
    )
    active_pad = torch.zeros((pad,), dtype=active.dtype, device=active.device)
    return (
        torch.cat((q_all, q_pad), dim=0),
        torch.cat((page_table_1, index_pad), dim=0),
        torch.cat((active, active_pad), dim=0),
        rows,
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

    q_all, page_table_1, active, live_rows = _reshape_live_inputs(
        q=q,
        indices=indices,
        topk_length=topk_length,
    )
    q_all, page_table_1, active, live_rows = _pad_rows4(
        q_all=q_all,
        page_table_1=page_table_1,
        active=active,
    )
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
    out = out[:live_rows]
    lse = lse[:live_rows]
    return out.unsqueeze(1), lse.unsqueeze(1)


def run_dsv4_sparse_mla_prefill_rows4_union_two_tier(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    extra_k_cache: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_topk_length: torch.Tensor,
    attn_sink: torch.Tensor | None,
    sm_scale: float,
    v_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact rows4-heads16 union prefill for main plus extra KV tiers."""

    q_all, page_table_1, active, live_rows = _reshape_live_inputs(
        q=q,
        indices=indices,
        topk_length=topk_length,
    )
    extra_page_table_1 = extra_indices.reshape(live_rows, -1).to(torch.int32).contiguous()
    extra_active = extra_topk_length.reshape(-1).to(torch.int32).contiguous()
    if extra_active.shape != (live_rows,):
        raise ValueError(
            f"extra_topk_length must have {live_rows} entries, got {tuple(extra_active.shape)}"
        )
    q_all, page_table_1, active, live_rows = _pad_rows4(
        q_all=q_all,
        page_table_1=page_table_1,
        active=active,
    )
    pad = int(q_all.shape[0]) - int(extra_page_table_1.shape[0])
    if pad:
        index_pad = torch.zeros(
            (pad, extra_page_table_1.shape[1]),
            dtype=extra_page_table_1.dtype,
            device=extra_page_table_1.device,
        )
        active_pad = torch.zeros((pad,), dtype=extra_active.dtype, device=extra_active.device)
        extra_page_table_1 = torch.cat((extra_page_table_1, index_pad), dim=0)
        extra_active = torch.cat((extra_active, active_pad), dim=0)
    out, lse = sparse_mla_prefill_rows4_union_two_tier_forward_dsv4(
        q_all=q_all,
        kv_cache=k_cache,
        page_table_1=page_table_1,
        active_token_counts=active,
        extra_kv_cache=extra_k_cache,
        extra_page_table_1=extra_page_table_1,
        extra_active_token_counts=extra_active,
        sm_scale=float(sm_scale),
        v_head_dim=int(v_head_dim),
        attn_sink=attn_sink,
        return_lse=True,
    )
    out = out[:live_rows]
    lse = lse[:live_rows]
    return out.unsqueeze(1), lse.unsqueeze(1)


__all__ = [
    "run_dsv4_sparse_mla_prefill_pair_intersection",
    "run_dsv4_sparse_mla_prefill_pair_reuse",
    "run_dsv4_sparse_mla_prefill_rows4_union",
    "run_dsv4_sparse_mla_prefill_rows4_union_two_tier",
]
