from __future__ import annotations

import pytest
import torch

from b12x.attention.mla.kernel_dsv4_prefill import (
    build_sparse_mla_prefill_rows4_union_tables,
)
from b12x.attention.mla.prefill_union import (
    build_sparse_mla_prefill_rows4_union_tables_cuda,
    build_sparse_mla_prefill_rows4_union_tables_cuda_into,
)

from .dsv4_rows4_test_utils import set_writable_torch_extensions_dir
from .helpers import require_sm120


@pytest.fixture(autouse=True)
def _torch_extensions_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    set_writable_torch_extensions_dir(monkeypatch)


def _make_union_inputs(width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rows = 8
    modulus = max(width * 2, 17)
    page_table = (
        torch.arange(rows * width, dtype=torch.int32, device=device)
        .reshape(rows, width)
        .remainder(modulus)
    )
    page_table[0, 0] = 7
    page_table[1, 0] = 7
    page_table[2, 0] = -1
    page_table[3, 0] = 9
    page_table[4, 0] = 13
    page_table[5, 0] = 13
    page_table[6, 0] = 15
    page_table[7, 0] = 15
    if width > 1:
        page_table[0, 1] = 7
        page_table[1, 1] = 8
        page_table[3, 1] = 7
        page_table[5].fill_(13)
    if width > 3:
        page_table[1, 3:] = -1
    active = torch.tensor(
        [width, min(4, width), 0, width + 3, -5, width, 1, width],
        dtype=torch.int32,
        device=device,
    )
    return page_table.contiguous(), active.contiguous()


def _pairs_by_group(
    union_indices: torch.Tensor,
    union_masks: torch.Tensor,
    union_counts: torch.Tensor,
) -> list[list[tuple[int, int]]]:
    indices_cpu = union_indices.detach().cpu()
    masks_cpu = union_masks.detach().cpu()
    counts_cpu = union_counts.detach().cpu()
    groups: list[list[tuple[int, int]]] = []
    for group_idx in range(int(counts_cpu.numel())):
        count = int(counts_cpu[group_idx].item())
        pairs = [
            (int(indices_cpu[group_idx, item].item()), int(masks_cpu[group_idx, item].item()))
            for item in range(count)
            if int(indices_cpu[group_idx, item].item()) >= 0
        ]
        groups.append(sorted(pairs))
    return groups


@pytest.mark.parametrize("width", [1, 7, 128, 512])
def test_cuda_rows4_union_builder_matches_python_reference(width: int) -> None:
    device = require_sm120()
    page_table, active = _make_union_inputs(width, device)

    expected = build_sparse_mla_prefill_rows4_union_tables(
        page_table_1=page_table,
        active_token_counts=active,
    )
    actual = build_sparse_mla_prefill_rows4_union_tables_cuda(
        page_table_1=page_table,
        active_token_counts=active,
    )
    torch.cuda.synchronize(device)

    assert actual[2].shape == expected[2].shape
    assert torch.equal(actual[2].cpu(), expected[2].cpu())
    assert _pairs_by_group(*actual) == _pairs_by_group(*expected)


def test_cuda_rows4_union_builder_into_reuses_caller_buffers() -> None:
    device = require_sm120()
    width = 128
    page_table, active = _make_union_inputs(width, device)
    groups = page_table.shape[0] // 4
    union_width = 4 * width
    union_indices = torch.full((groups, union_width), -333, dtype=torch.int32, device=device)
    union_masks = torch.full((groups, union_width), -444, dtype=torch.int32, device=device)
    union_counts = torch.full((groups,), -555, dtype=torch.int32, device=device)

    result = build_sparse_mla_prefill_rows4_union_tables_cuda_into(
        page_table_1=page_table,
        active_token_counts=active,
        union_indices=union_indices,
        union_masks=union_masks,
        union_counts=union_counts,
    )
    expected = build_sparse_mla_prefill_rows4_union_tables(
        page_table_1=page_table,
        active_token_counts=active,
    )
    torch.cuda.synchronize(device)

    assert result[0] is union_indices
    assert result[1] is union_masks
    assert result[2] is union_counts
    assert _pairs_by_group(union_indices, union_masks, union_counts) == _pairs_by_group(
        *expected
    )


def test_cuda_rows4_union_builder_rejects_invalid_shape_contracts() -> None:
    device = require_sm120()
    page_table = torch.zeros((5, 128), dtype=torch.int32, device=device)
    active = torch.zeros((5,), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="multiple of 4"):
        build_sparse_mla_prefill_rows4_union_tables_cuda(
            page_table_1=page_table,
            active_token_counts=active,
        )

    page_table = torch.zeros((4, 513), dtype=torch.int32, device=device)
    active = torch.zeros((4,), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match=r"\[1, 512\]"):
        build_sparse_mla_prefill_rows4_union_tables_cuda(
            page_table_1=page_table,
            active_token_counts=active,
        )
