"""Planning contract for the DSv4 sparse-MLA prefill V2 kernel.

The existing pair-reuse prototype is intentionally narrow: it is exact only
when adjacent query rows have identical sparse page lists.  The V2 kernel must
instead match the live SGLang prefill ABI and handle adjacent rows with high
overlap but non-identical sparse indices.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

_SM120_MAX_SMEM_PER_CTA = 99 * 1024

_DSV4_HEADS = 64
_DSV4_HEADS_PER_CTA = 16
_DSV4_HEAD_DIM = 512
_DSV4_NOPE_DIM = 448
_DSV4_ROPE_DIM = 64
_DSV4_GROUP_SIZE = 64
_DSV4_SCALE_GROUPS = _DSV4_NOPE_DIM // _DSV4_GROUP_SIZE
_DSV4_TOKEN_TILE = 32
_DSV4_MAX_TOPK = 128
_DSV4_PAGE_SIZE = 256
_DSV4_PACKED_KV_WIDTH = 584
_DSV4_PREFILL_Q_ROWS = 2


@dataclass(frozen=True)
class DSV4SparseMLAPrefillV2Plan:
    """Shape and resource contract for the prefill-shaped DSv4 MLA kernel."""

    rows: int
    head_tiles: int
    row_groups: int
    query_rows_per_cta: int
    heads_per_cta: int
    token_tile: int
    max_topk: int
    kv_page_size: int
    packed_kv_width: int
    shared_bytes: int
    smem_limit: int
    uses_union_residual_pages: bool
    requires_identical_adjacent_rows: bool
    caller_owned_output: bool

    @property
    def fits_sm120_smem(self) -> bool:
        return self.shared_bytes < self.smem_limit


def estimate_sparse_mla_prefill_v2_shared_bytes(
    *,
    query_rows_per_cta: int = _DSV4_PREFILL_Q_ROWS,
    heads_per_cta: int = _DSV4_HEADS_PER_CTA,
    token_tile: int = _DSV4_TOKEN_TILE,
    max_topk: int = _DSV4_MAX_TOPK,
) -> int:
    """Estimate the V2 CTA shared-memory footprint.

    The estimate mirrors the current DSv4 decode constants, then adds the
    row-local hash/residual scratch needed for exact union/intersection staging.
    Output accumulators stay register-resident; putting them back in shared
    memory is the mistake that made the V1 prefill path one-CTA-per-SM.
    """

    q_stage = query_rows_per_cta * heads_per_cta * _DSV4_HEAD_DIM * 2
    kv_nope_group = token_tile * 8 * 16
    kv_nope_qk = _DSV4_SCALE_GROUPS * kv_nope_group
    kv_rope = token_tile * _DSV4_ROPE_DIM * 2
    kv_stage = kv_nope_qk + kv_rope
    scale_stage = token_tile * _DSV4_SCALE_GROUPS * 4
    token_idx = token_tile * 4
    row_hash = query_rows_per_cta * (2 * max_topk) * 4
    residual_queue = query_rows_per_cta * max_topk * 4
    return q_stage + kv_stage + scale_stage + token_idx + row_hash + residual_queue


def _check_dtype(name: str, tensor: torch.Tensor, expected: torch.dtype) -> None:
    if tensor.dtype != expected:
        raise ValueError(f"{name} must be {expected}, got {tensor.dtype}")


def _check_kv_dtype(kv_cache: torch.Tensor) -> None:
    allowed = {torch.uint8}
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is not None:
        allowed.add(fp8)
    if kv_cache.dtype not in allowed:
        raise ValueError(f"kv_cache must be uint8/float8_e4m3fn, got {kv_cache.dtype}")


def _q_rows_and_heads(q: torch.Tensor) -> tuple[int, int]:
    if q.ndim == 4:
        if q.shape[1] != 1:
            raise ValueError(f"q must have singleton s_q dimension, got {tuple(q.shape)}")
        rows, heads, head_dim = int(q.shape[0]), int(q.shape[2]), int(q.shape[3])
    elif q.ndim == 3:
        rows, heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    else:
        raise ValueError(f"q must be [rows,1,64,512] or [rows,64,512], got {tuple(q.shape)}")
    if (heads, head_dim) != (_DSV4_HEADS, _DSV4_HEAD_DIM):
        raise ValueError(f"q must have heads/head_dim=(64,512), got {(heads, head_dim)}")
    return rows, heads


def _check_indices(indices: torch.Tensor, rows: int) -> None:
    _check_dtype("indices", indices, torch.int32)
    if indices.ndim == 3:
        expected = (rows, 1, _DSV4_MAX_TOPK)
    elif indices.ndim == 2:
        expected = (rows, _DSV4_MAX_TOPK)
    else:
        raise ValueError(f"indices must be [rows,1,128] or [rows,128], got {tuple(indices.shape)}")
    if tuple(indices.shape) != expected:
        raise ValueError(f"indices must be {expected}, got {tuple(indices.shape)}")


def _check_kv_cache(kv_cache: torch.Tensor) -> None:
    _check_kv_dtype(kv_cache)
    if kv_cache.ndim == 4:
        if tuple(kv_cache.shape[1:]) != (_DSV4_PAGE_SIZE, 1, _DSV4_PACKED_KV_WIDTH):
            raise ValueError(
                "kv_cache must be [pages,256,1,584] for page-major DSv4, "
                f"got {tuple(kv_cache.shape)}"
            )
        return
    if kv_cache.ndim == 2:
        if int(kv_cache.shape[1]) != _DSV4_PAGE_SIZE * _DSV4_PACKED_KV_WIDTH:
            raise ValueError(
                "raw kv_cache rows must be 256*584 bytes wide, "
                f"got {tuple(kv_cache.shape)}"
            )
        return
    raise ValueError(f"kv_cache must be page-major 4D or raw 2D, got {tuple(kv_cache.shape)}")


def plan_sparse_mla_prefill_v2_dsv4(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None = None,
    v_head_dim: int = _DSV4_HEAD_DIM,
    query_rows_per_cta: int = _DSV4_PREFILL_Q_ROWS,
) -> DSV4SparseMLAPrefillV2Plan:
    """Validate and plan the live DSv4 prefill-shaped sparse MLA contract."""

    _check_dtype("q", q, torch.bfloat16)
    rows, heads = _q_rows_and_heads(q)
    _check_kv_cache(kv_cache)
    _check_indices(indices, rows)
    if topk_length is not None:
        _check_dtype("topk_length", topk_length, torch.int32)
        if tuple(topk_length.shape) != (rows,):
            raise ValueError(f"topk_length must be int32[{rows}], got {tuple(topk_length.shape)}")
    if int(v_head_dim) != _DSV4_HEAD_DIM:
        raise ValueError(f"v_head_dim must be {_DSV4_HEAD_DIM}, got {v_head_dim}")
    if query_rows_per_cta != _DSV4_PREFILL_Q_ROWS:
        raise ValueError("V2 plan currently supports exactly two query rows per CTA")

    head_tiles = (heads + _DSV4_HEADS_PER_CTA - 1) // _DSV4_HEADS_PER_CTA
    shared_bytes = estimate_sparse_mla_prefill_v2_shared_bytes(
        query_rows_per_cta=query_rows_per_cta,
        heads_per_cta=_DSV4_HEADS_PER_CTA,
        token_tile=_DSV4_TOKEN_TILE,
        max_topk=_DSV4_MAX_TOPK,
    )
    plan = DSV4SparseMLAPrefillV2Plan(
        rows=rows,
        head_tiles=head_tiles,
        row_groups=(rows + query_rows_per_cta - 1) // query_rows_per_cta,
        query_rows_per_cta=query_rows_per_cta,
        heads_per_cta=_DSV4_HEADS_PER_CTA,
        token_tile=_DSV4_TOKEN_TILE,
        max_topk=_DSV4_MAX_TOPK,
        kv_page_size=_DSV4_PAGE_SIZE,
        packed_kv_width=_DSV4_PACKED_KV_WIDTH,
        shared_bytes=shared_bytes,
        smem_limit=_SM120_MAX_SMEM_PER_CTA,
        uses_union_residual_pages=True,
        requires_identical_adjacent_rows=False,
        caller_owned_output=True,
    )
    if not plan.fits_sm120_smem:
        raise ValueError(
            f"planned shared memory {plan.shared_bytes} exceeds SM120 limit {plan.smem_limit}"
        )
    return plan


def supports_sparse_mla_prefill_v2_dsv4_contract(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None = None,
    v_head_dim: int = _DSV4_HEAD_DIM,
) -> bool:
    try:
        plan_sparse_mla_prefill_v2_dsv4(
            q=q,
            kv_cache=kv_cache,
            indices=indices,
            topk_length=topk_length,
            v_head_dim=v_head_dim,
        )
    except ValueError:
        return False
    return True


__all__ = [
    "DSV4SparseMLAPrefillV2Plan",
    "estimate_sparse_mla_prefill_v2_shared_bytes",
    "plan_sparse_mla_prefill_v2_dsv4",
    "supports_sparse_mla_prefill_v2_dsv4_contract",
]
