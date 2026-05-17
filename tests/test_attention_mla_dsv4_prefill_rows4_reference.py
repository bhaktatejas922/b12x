from __future__ import annotations

import pytest
import torch

from b12x.cute.sm120.sparse_mla_prefill_dsv4 import (
    run_dsv4_sparse_mla_prefill_rows4_union,
    run_dsv4_sparse_mla_prefill_rows4_union_two_tier,
)

from .dsv4_rows4_test_utils import (
    DSV4_HEAD_DIM,
    DSV4_V_HEAD_DIM,
    assert_dsv4_close,
    dsv4_reference_for_case,
    make_dsv4_rows4_case,
    set_writable_torch_extensions_dir,
    skip_if_known_rows4_compile_failure,
)
from .helpers import require_sm120


@pytest.fixture(autouse=True)
def _torch_extensions_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    set_writable_torch_extensions_dir(monkeypatch)


@pytest.mark.parametrize(
    ("requested_rows", "compress_ratio", "use_sink"),
    [
        (1, 0, True),
        (3, 4, False),
        (4, 128, True),
        (5, 4, True),
        (8, 0, False),
    ],
)
def test_rows4_prefill_wrapper_matches_dsv4_reference(
    monkeypatch: pytest.MonkeyPatch,
    requested_rows: int,
    compress_ratio: int,
    use_sink: bool,
) -> None:
    device = require_sm120()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ENABLE_KERNEL", "1")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")
    case = make_dsv4_rows4_case(
        rows=requested_rows,
        width=128,
        compress_ratio=compress_ratio,
        seed=20260517 + requested_rows + compress_ratio,
        device=device,
    )
    sink = case["sink"] if use_sink else None

    try:
        if compress_ratio == 0:
            actual, actual_lse = run_dsv4_sparse_mla_prefill_rows4_union(
                q=case["q"],
                k_cache=case["cache"],
                indices=case["indices"],
                topk_length=case["active"],
                attn_sink=sink,
                sm_scale=DSV4_HEAD_DIM**-0.5,
                v_head_dim=DSV4_V_HEAD_DIM,
            )
        else:
            actual, actual_lse = run_dsv4_sparse_mla_prefill_rows4_union_two_tier(
                q=case["q"],
                k_cache=case["cache"],
                indices=case["indices"],
                topk_length=case["active"],
                extra_k_cache=case["extra_cache"],
                extra_indices=case["extra_indices"],
                extra_topk_length=case["extra_active"],
                attn_sink=sink,
                sm_scale=DSV4_HEAD_DIM**-0.5,
                v_head_dim=DSV4_V_HEAD_DIM,
            )
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    expected, expected_lse = dsv4_reference_for_case(case, attn_sink=sink)
    torch.cuda.synchronize(device)

    assert actual.shape == (requested_rows, 1, 64, 512)
    assert actual_lse.shape == (requested_rows, 1, 64)
    assert_dsv4_close(
        actual=actual[:, 0],
        actual_lse=actual_lse[:, 0],
        expected=expected,
        expected_lse=expected_lse,
    )
