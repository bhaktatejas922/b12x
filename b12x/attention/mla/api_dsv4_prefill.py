"""Opt-in DSv4 sparse MLA prefill prototype API."""

from __future__ import annotations

import torch

from .dsv4_prefill_plan import (
    DSV4SparseMLAPrefillV2Plan,
    estimate_sparse_mla_prefill_v2_shared_bytes,
    plan_sparse_mla_prefill_v2_dsv4,
    supports_sparse_mla_prefill_v2_dsv4_contract,
)
from .kernel_dsv4_prefill import (
    build_sparse_mla_prefill_pair_intersection_tables,
    run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel,
    run_sparse_mla_prefill_rows4_heads16_union_kernel,
    run_sparse_mla_prefill_pair_intersection_kernel,
    run_sparse_mla_prefill_pair_reuse_kernel,
    supports_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel,
    supports_sparse_mla_prefill_rows4_heads16_union_kernel,
    supports_sparse_mla_prefill_pair_reuse_kernel,
)
from .prefill_union import build_sparse_mla_prefill_rows4_union_tables_cuda

_LN2 = 0.6931471805599453


def sparse_mla_prefill_pair_reuse_forward_dsv4(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run the Q_TILE=2 adjacent-pair prefill prototype.

    This is exact only when rows ``2n`` and ``2n+1`` have identical sparse
    indices and active lengths.  The function performs shape validation only;
    it does not synchronize to inspect tensor values.
    """

    if not supports_sparse_mla_prefill_pair_reuse_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        v_head_dim=int(v_head_dim),
    ):
        raise ValueError(
            "unsupported DSv4 prefill pair-reuse shape; expected "
            "bf16[even_rows,64,512], int32[rows,128], v_head_dim=512"
        )
    output = torch.empty(
        (q_all.shape[0], q_all.shape[1], int(v_head_dim)),
        dtype=q_all.dtype,
        device=q_all.device,
    )
    lse_output = (
        torch.empty((q_all.shape[0], q_all.shape[1]), dtype=torch.float32, device=q_all.device)
        if return_lse
        else None
    )
    run_sparse_mla_prefill_pair_reuse_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        active_token_counts=active_token_counts,
        sm_scale=float(sm_scale),
        output=output,
        lse_output=lse_output,
    )
    if return_lse:
        assert lse_output is not None
        return output, lse_output * _LN2
    return output


def sparse_mla_prefill_pair_intersection_forward_dsv4(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run exact Q_TILE=2 prefill with compact common/residual token lists.

    The metadata builder allocates temporary tensors, so this wrapper is for
    focused benchmarking and pre-capture setup. Serving graph capture should
    call the lower-level kernel with already-built lists.
    """

    if int(v_head_dim) != q_all.shape[-1]:
        raise ValueError(f"v_head_dim must match q head dim, got {v_head_dim}")
    tables = build_sparse_mla_prefill_pair_intersection_tables(
        page_table_1=page_table_1,
        active_token_counts=active_token_counts,
    )
    output = torch.empty(
        (q_all.shape[0], q_all.shape[1], int(v_head_dim)),
        dtype=q_all.dtype,
        device=q_all.device,
    )
    lse_output = (
        torch.empty((q_all.shape[0], q_all.shape[1]), dtype=torch.float32, device=q_all.device)
        if return_lse
        else None
    )
    run_sparse_mla_prefill_pair_intersection_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        common_indices=tables[0],
        common_counts=tables[1],
        residual0_indices=tables[2],
        residual0_counts=tables[3],
        residual1_indices=tables[4],
        residual1_counts=tables[5],
        sm_scale=float(sm_scale),
        output=output,
        lse_output=lse_output,
    )
    if return_lse:
        assert lse_output is not None
        return output, lse_output * _LN2
    return output


def sparse_mla_prefill_rows4_union_forward_dsv4(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    attn_sink: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run exact 4-row x 16-head sparse prefill with CUDA-built union masks."""

    if int(v_head_dim) != q_all.shape[-1]:
        raise ValueError(f"v_head_dim must match q head dim, got {v_head_dim}")
    tables = build_sparse_mla_prefill_rows4_union_tables_cuda(
        page_table_1=page_table_1,
        active_token_counts=active_token_counts,
    )
    output = torch.empty(
        (q_all.shape[0], q_all.shape[1], int(v_head_dim)),
        dtype=q_all.dtype,
        device=q_all.device,
    )
    lse_log2 = torch.empty((q_all.shape[0], q_all.shape[1]), dtype=torch.float32, device=q_all.device)
    if not supports_sparse_mla_prefill_rows4_heads16_union_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        union_indices=tables[0],
        union_masks=tables[1],
        union_counts=tables[2],
        v_head_dim=int(v_head_dim),
    ):
        raise ValueError(
            "unsupported DSv4 rows4 prefill union shape; expected "
            "bf16[4n,64,512], page-major KV cache, int32[rows,width<=512]"
        )
    run_sparse_mla_prefill_rows4_heads16_union_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        union_indices=tables[0],
        union_masks=tables[1],
        union_counts=tables[2],
        sm_scale=float(sm_scale),
        output=output,
        lse_output=lse_log2,
    )
    lse = lse_log2 * _LN2
    if attn_sink is not None:
        sink = attn_sink[: q_all.shape[1]].to(torch.float32).unsqueeze(0)
        sink_scale = torch.sigmoid(lse - sink).to(output.dtype)
        output.mul_(sink_scale.unsqueeze(-1))
        lse = torch.logaddexp(lse, sink)
    if return_lse:
        return output, lse
    return output


def sparse_mla_prefill_rows4_union_two_tier_forward_dsv4(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor | None,
    extra_kv_cache: torch.Tensor,
    extra_page_table_1: torch.Tensor,
    extra_active_token_counts: torch.Tensor | None,
    sm_scale: float,
    v_head_dim: int,
    attn_sink: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run exact 4-row x 16-head sparse prefill for main and extra KV tiers."""

    if int(v_head_dim) != q_all.shape[-1]:
        raise ValueError(f"v_head_dim must match q head dim, got {v_head_dim}")
    if active_token_counts is None:
        active_token_counts = torch.full(
            (q_all.shape[0],),
            int(page_table_1.shape[1]),
            dtype=torch.int32,
            device=q_all.device,
        )
    else:
        active_token_counts = active_token_counts.reshape(-1).to(torch.int32).contiguous()
    if extra_active_token_counts is None:
        extra_active_token_counts = torch.full(
            (q_all.shape[0],),
            int(extra_page_table_1.shape[1]),
            dtype=torch.int32,
            device=q_all.device,
        )
    else:
        extra_active_token_counts = (
            extra_active_token_counts.reshape(-1).to(torch.int32).contiguous()
        )
    page_table_1 = page_table_1.reshape(q_all.shape[0], -1).to(torch.int32).contiguous()
    extra_page_table_1 = (
        extra_page_table_1.reshape(q_all.shape[0], -1).to(torch.int32).contiguous()
    )

    tables = build_sparse_mla_prefill_rows4_union_tables_cuda(
        page_table_1=page_table_1,
        active_token_counts=active_token_counts,
    )
    extra_tables = build_sparse_mla_prefill_rows4_union_tables_cuda(
        page_table_1=extra_page_table_1,
        active_token_counts=extra_active_token_counts,
    )
    output = torch.empty(
        (q_all.shape[0], q_all.shape[1], int(v_head_dim)),
        dtype=q_all.dtype,
        device=q_all.device,
    )
    lse_log2 = torch.empty((q_all.shape[0], q_all.shape[1]), dtype=torch.float32, device=q_all.device)
    if not supports_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        union_indices=tables[0],
        union_masks=tables[1],
        union_counts=tables[2],
        extra_kv_cache=extra_kv_cache,
        extra_union_indices=extra_tables[0],
        extra_union_masks=extra_tables[1],
        extra_union_counts=extra_tables[2],
        v_head_dim=int(v_head_dim),
    ):
        raise ValueError(
            "unsupported DSv4 rows4 two-tier prefill union shape; expected "
            "bf16[4n,64,512], page-major KV caches, int32 rows4 union tables"
        )
    run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        union_indices=tables[0],
        union_masks=tables[1],
        union_counts=tables[2],
        extra_kv_cache=extra_kv_cache,
        extra_union_indices=extra_tables[0],
        extra_union_masks=extra_tables[1],
        extra_union_counts=extra_tables[2],
        sm_scale=float(sm_scale),
        output=output,
        lse_output=lse_log2,
    )
    lse = lse_log2 * _LN2
    if attn_sink is not None:
        sink = attn_sink[: q_all.shape[1]].to(torch.float32).unsqueeze(0)
        sink_scale = torch.sigmoid(lse - sink).to(output.dtype)
        output.mul_(sink_scale.unsqueeze(-1))
        lse = torch.logaddexp(lse, sink)
    if return_lse:
        return output, lse
    return output


__all__ = [
    "DSV4SparseMLAPrefillV2Plan",
    "build_sparse_mla_prefill_pair_intersection_tables",
    "estimate_sparse_mla_prefill_v2_shared_bytes",
    "plan_sparse_mla_prefill_v2_dsv4",
    "run_sparse_mla_prefill_pair_intersection_kernel",
    "sparse_mla_prefill_pair_intersection_forward_dsv4",
    "sparse_mla_prefill_pair_reuse_forward_dsv4",
    "sparse_mla_prefill_rows4_union_forward_dsv4",
    "sparse_mla_prefill_rows4_union_two_tier_forward_dsv4",
    "supports_sparse_mla_prefill_v2_dsv4_contract",
]
