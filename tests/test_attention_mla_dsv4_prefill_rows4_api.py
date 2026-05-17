from __future__ import annotations

import pytest
import torch

from b12x.cute.sm120.sparse_mla_prefill_dsv4 import (
    _ceil_to_rows4,
    _pad_rows4,
    _reshape_live_inputs,
)


@pytest.mark.parametrize(
    ("rows", "expected"),
    [(0, 0), (1, 4), (3, 4), (4, 4), (5, 8), (1038, 1040)],
)
def test_ceil_to_rows4(rows: int, expected: int) -> None:
    assert _ceil_to_rows4(rows) == expected


def test_reshape_live_inputs_flattens_flashmla_layout() -> None:
    q = torch.arange(3 * 1 * 2 * 512, dtype=torch.float32).reshape(3, 1, 2, 512)
    q = q.to(torch.bfloat16)
    indices = torch.tensor(
        [[[0, 1, 2, 3]], [[4, 5, 6, 7]], [[8, 9, 10, 11]]],
        dtype=torch.int64,
    )
    topk_length = torch.tensor([4, 3, 2], dtype=torch.int64)

    q_all, page_table_1, active, live_rows = _reshape_live_inputs(
        q=q,
        indices=indices,
        topk_length=topk_length,
    )

    assert live_rows == 3
    assert q_all.shape == (3, 2, 512)
    assert q_all.is_contiguous()
    assert page_table_1.shape == (3, 4)
    assert page_table_1.dtype == torch.int32
    assert active.shape == (3,)
    assert active.dtype == torch.int32
    assert torch.equal(page_table_1[1], torch.tensor([4, 5, 6, 7], dtype=torch.int32))
    assert torch.equal(active, torch.tensor([4, 3, 2], dtype=torch.int32))


def test_reshape_live_inputs_rejects_non_flashmla_q_shape() -> None:
    q = torch.zeros((3, 2, 2, 512), dtype=torch.bfloat16)
    indices = torch.zeros((3, 1, 4), dtype=torch.int32)
    active = torch.ones((3,), dtype=torch.int32)

    with pytest.raises(ValueError, match="q must be"):
        _reshape_live_inputs(q=q, indices=indices, topk_length=active)


def test_reshape_live_inputs_rejects_active_length_mismatch() -> None:
    q = torch.zeros((3, 1, 2, 512), dtype=torch.bfloat16)
    indices = torch.zeros((3, 1, 4), dtype=torch.int32)
    active = torch.ones((2,), dtype=torch.int32)

    with pytest.raises(ValueError, match="topk_length"):
        _reshape_live_inputs(q=q, indices=indices, topk_length=active)


def test_pad_rows4_zeroes_padded_rows_and_active_counts() -> None:
    q_all = torch.ones((5, 2, 512), dtype=torch.bfloat16)
    page_table_1 = torch.arange(15, dtype=torch.int32).reshape(5, 3)
    active = torch.full((5,), 3, dtype=torch.int32)

    padded_q, padded_page_table, padded_active, live_rows = _pad_rows4(
        q_all=q_all,
        page_table_1=page_table_1,
        active=active,
    )

    assert live_rows == 5
    assert padded_q.shape == (8, 2, 512)
    assert padded_page_table.shape == (8, 3)
    assert padded_active.shape == (8,)
    assert torch.equal(padded_q[:5], q_all)
    assert torch.equal(padded_page_table[:5], page_table_1)
    assert torch.equal(padded_active[:5], active)
    assert torch.count_nonzero(padded_q[5:]) == 0
    assert torch.count_nonzero(padded_page_table[5:]) == 0
    assert torch.count_nonzero(padded_active[5:]) == 0


def test_pad_rows4_keeps_exact_rows4_inputs_without_reallocating() -> None:
    q_all = torch.ones((4, 2, 512), dtype=torch.bfloat16)
    page_table_1 = torch.arange(12, dtype=torch.int32).reshape(4, 3)
    active = torch.full((4,), 3, dtype=torch.int32)

    padded_q, padded_page_table, padded_active, live_rows = _pad_rows4(
        q_all=q_all,
        page_table_1=page_table_1,
        active=active,
    )

    assert live_rows == 4
    assert padded_q is q_all
    assert padded_page_table is page_table_1
    assert padded_active is active
