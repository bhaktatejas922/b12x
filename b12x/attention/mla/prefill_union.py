"""CUDA metadata builders for DSv4 sparse-MLA prefill prototypes."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


logger = logging.getLogger(__name__)

_ROWS4 = 4

# Bump when the pybind ABI or tensor contract changes.  The extension cache is
# often mounted across image revisions on the benchmark hosts.
_EXTENSION_ABI_VERSION = 5


@lru_cache(maxsize=1)
def _load_extension():
    source = Path(__file__).with_name("prefill_union.cu")
    verbose = os.getenv("B12X_MLA_PREFILL_UNION_VERBOSE_BUILD", "0") == "1"
    return load(
        name=f"b12x_mla_prefill_union_ext_v{_EXTENSION_ABI_VERSION}",
        sources=[str(source)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
        verbose=verbose,
    )


def build_sparse_mla_prefill_rows4_union_tables_cuda(
    *,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build rows4 token-union tables on the current CUDA stream.

    The output contract matches
    :func:`kernel_dsv4_prefill.build_sparse_mla_prefill_rows4_union_tables`:
    ``union_indices`` and ``union_masks`` are int32[group_count, 4 * width],
    while ``union_counts`` is int32[group_count].  Output order is intentionally
    not stable because the CUDA builder uses parallel hash insertion; the
    attention consumer treats the union as a set plus row-bit mask.
    """

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "building DSv4 rows4 prefill union tables allocates and is not "
            "safe during CUDA graph capture"
        )
    if page_table_1.dtype != torch.int32 or page_table_1.ndim != 2:
        raise ValueError("page_table_1 must be int32[rows,width]")
    if not page_table_1.is_cuda:
        raise ValueError("page_table_1 must be CUDA")
    rows, width = map(int, page_table_1.shape)
    if rows % _ROWS4 != 0:
        raise ValueError("page_table_1 rows must be a multiple of 4 for rows4 union")
    if width <= 0 or width > 512:
        raise ValueError(f"page_table_1 width must be in [1, 512], got {width}")
    if active_token_counts.dtype != torch.int32 or active_token_counts.shape != (rows,):
        raise ValueError("active_token_counts must be int32[rows]")
    if active_token_counts.device != page_table_1.device:
        raise ValueError("active_token_counts must be on the same device as page_table_1")
    if not page_table_1.is_contiguous():
        raise ValueError("page_table_1 must be contiguous")
    if not active_token_counts.is_contiguous():
        raise ValueError("active_token_counts must be contiguous")

    ext = _load_extension()
    return tuple(ext.build_rows4_union(page_table_1, active_token_counts))


def build_sparse_mla_prefill_rows4_union_tables_cuda_into(
    *,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
    union_indices: torch.Tensor,
    union_masks: torch.Tensor,
    union_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build rows4 token-union tables into caller-owned CUDA tensors."""

    if page_table_1.dtype != torch.int32 or page_table_1.ndim != 2:
        raise ValueError("page_table_1 must be int32[rows,width]")
    if not page_table_1.is_cuda:
        raise ValueError("page_table_1 must be CUDA")
    rows, width = map(int, page_table_1.shape)
    if rows % _ROWS4 != 0:
        raise ValueError("page_table_1 rows must be a multiple of 4 for rows4 union")
    if width <= 0 or width > 512:
        raise ValueError(f"page_table_1 width must be in [1, 512], got {width}")
    groups = rows // _ROWS4
    union_width = _ROWS4 * width
    if active_token_counts.dtype != torch.int32 or active_token_counts.shape != (rows,):
        raise ValueError("active_token_counts must be int32[rows]")
    if union_indices.dtype != torch.int32 or union_indices.shape != (groups, union_width):
        raise ValueError(
            f"union_indices must be int32[{groups},{union_width}], got {tuple(union_indices.shape)}"
        )
    if union_masks.dtype != torch.int32 or union_masks.shape != (groups, union_width):
        raise ValueError(
            f"union_masks must be int32[{groups},{union_width}], got {tuple(union_masks.shape)}"
        )
    if union_counts.dtype != torch.int32 or union_counts.shape != (groups,):
        raise ValueError(f"union_counts must be int32[{groups}], got {tuple(union_counts.shape)}")
    for name, tensor in (
        ("active_token_counts", active_token_counts),
        ("union_indices", union_indices),
        ("union_masks", union_masks),
        ("union_counts", union_counts),
    ):
        if tensor.device != page_table_1.device:
            raise ValueError(f"{name} must be on the same device as page_table_1")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if not page_table_1.is_contiguous():
        raise ValueError("page_table_1 must be contiguous")

    ext = _load_extension()
    ext.build_rows4_union_into(
        page_table_1,
        active_token_counts,
        union_indices,
        union_masks,
        union_counts,
    )
    return union_indices, union_masks, union_counts


__all__ = [
    "build_sparse_mla_prefill_rows4_union_tables_cuda",
    "build_sparse_mla_prefill_rows4_union_tables_cuda_into",
]
