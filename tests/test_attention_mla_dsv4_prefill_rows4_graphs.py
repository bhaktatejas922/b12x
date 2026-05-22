from __future__ import annotations

import pytest
import torch

from b12x.attention.mla.kernel_dsv4_prefill import (
    run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel,
    run_sparse_mla_prefill_rows4_heads16_union_kernel,
)
from b12x.attention.mla.prefill_union import (
    build_sparse_mla_prefill_rows4_union_tables_cuda_into,
)

from .dsv4_rows4_test_utils import (
    DSV4_HEAD_DIM,
    DSV4_HEADS,
    DSV4_V_HEAD_DIM,
    assert_dsv4_close,
    dsv4_reference_for_case,
    make_dsv4_rows4_case,
    rows4_capacity,
    set_writable_torch_extensions_dir,
    skip_if_known_rows4_compile_failure,
)
from .helpers import require_sm120


@pytest.fixture(autouse=True)
def _torch_extensions_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    set_writable_torch_extensions_dir(monkeypatch)


class _Rows4GraphHarness:
    def __init__(
        self,
        *,
        capacity_rows: int,
        width: int,
        compress_ratio: int,
        cache_case: dict[str, torch.Tensor],
        direct_q: bool,
    ) -> None:
        self.capacity_rows = capacity_rows
        self.width = width
        self.compress_ratio = compress_ratio
        self.cache_case = cache_case
        self.direct_q = direct_q
        device = cache_case["cache"].device
        dtype = cache_case["q"].dtype
        self.q_all = torch.empty(
            (capacity_rows, DSV4_HEADS, DSV4_HEAD_DIM),
            dtype=dtype,
            device=device,
        )
        self.page_ws = torch.zeros((capacity_rows, width), dtype=torch.int32, device=device)
        self.active_ws = torch.zeros((capacity_rows,), dtype=torch.int32, device=device)
        groups = capacity_rows // 4
        self.union_indices = torch.empty((groups, 4 * width), dtype=torch.int32, device=device)
        self.union_masks = torch.empty((groups, 4 * width), dtype=torch.int32, device=device)
        self.union_counts = torch.empty((groups,), dtype=torch.int32, device=device)
        self.output = torch.empty(
            (capacity_rows, DSV4_HEADS, DSV4_V_HEAD_DIM),
            dtype=dtype,
            device=device,
        )
        self.lse_log2 = torch.empty((capacity_rows, DSV4_HEADS), dtype=torch.float32, device=device)
        self.lse = torch.empty((capacity_rows, DSV4_HEADS), dtype=torch.float32, device=device)
        self.sink_f32 = cache_case["sink"].to(torch.float32).reshape(1, DSV4_HEADS)
        self.sink_scratch = torch.empty((capacity_rows, DSV4_HEADS), dtype=torch.float32, device=device)
        self.sink_scale = torch.empty((capacity_rows, DSV4_HEADS), dtype=torch.float32, device=device)
        self.sink_scale_cast = torch.empty((capacity_rows, DSV4_HEADS), dtype=dtype, device=device)
        self.extra_page_ws: torch.Tensor | None = None
        self.extra_active_ws: torch.Tensor | None = None
        self.extra_union_indices: torch.Tensor | None = None
        self.extra_union_masks: torch.Tensor | None = None
        self.extra_union_counts: torch.Tensor | None = None
        if compress_ratio != 0:
            extra_width = int(cache_case["extra_indices"].shape[1])
            self.extra_page_ws = torch.zeros(
                (capacity_rows, extra_width), dtype=torch.int32, device=device
            )
            self.extra_active_ws = torch.zeros((capacity_rows,), dtype=torch.int32, device=device)
            self.extra_union_indices = torch.empty(
                (groups, 4 * extra_width), dtype=torch.int32, device=device
            )
            self.extra_union_masks = torch.empty(
                (groups, 4 * extra_width), dtype=torch.int32, device=device
            )
            self.extra_union_counts = torch.empty((groups,), dtype=torch.int32, device=device)

    def prepare(self, case: dict[str, torch.Tensor]) -> None:
        rows = int(case["q"].shape[0])
        self.q_all.zero_()
        self.q_all[:rows].copy_(case["q"][:, 0])
        self.page_ws.fill_(-1)
        self.active_ws.zero_()
        self.page_ws[:rows].copy_(case["indices"])
        self.active_ws[:rows].copy_(case["active"])
        if self.compress_ratio != 0:
            assert self.extra_page_ws is not None
            assert self.extra_active_ws is not None
            self.extra_page_ws.fill_(-1)
            self.extra_active_ws.zero_()
            self.extra_page_ws[:rows].copy_(case["extra_indices"])
            self.extra_active_ws[:rows].copy_(case["extra_active"])

    def run(self) -> tuple[torch.Tensor, torch.Tensor]:
        build_sparse_mla_prefill_rows4_union_tables_cuda_into(
            page_table_1=self.page_ws,
            active_token_counts=self.active_ws,
            union_indices=self.union_indices,
            union_masks=self.union_masks,
            union_counts=self.union_counts,
        )
        if self.compress_ratio == 0:
            run_sparse_mla_prefill_rows4_heads16_union_kernel(
                q_all=self.q_all,
                kv_cache=self.cache_case["cache"],
                union_indices=self.union_indices,
                union_masks=self.union_masks,
                union_counts=self.union_counts,
                sm_scale=DSV4_HEAD_DIM**-0.5,
                output=self.output,
                lse_output=self.lse_log2,
            )
        else:
            assert self.extra_page_ws is not None
            assert self.extra_active_ws is not None
            assert self.extra_union_indices is not None
            assert self.extra_union_masks is not None
            assert self.extra_union_counts is not None
            build_sparse_mla_prefill_rows4_union_tables_cuda_into(
                page_table_1=self.extra_page_ws,
                active_token_counts=self.extra_active_ws,
                union_indices=self.extra_union_indices,
                union_masks=self.extra_union_masks,
                union_counts=self.extra_union_counts,
            )
            run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
                q_all=self.q_all,
                kv_cache=self.cache_case["cache"],
                union_indices=self.union_indices,
                union_masks=self.union_masks,
                union_counts=self.union_counts,
                extra_kv_cache=self.cache_case["extra_cache"],
                extra_union_indices=self.extra_union_indices,
                extra_union_masks=self.extra_union_masks,
                extra_union_counts=self.extra_union_counts,
                sm_scale=DSV4_HEAD_DIM**-0.5,
                output=self.output,
                lse_output=self.lse_log2,
            )
        torch.mul(self.lse_log2, 0.6931471805599453, out=self.lse)
        torch.sub(self.lse, self.sink_f32, out=self.sink_scratch)
        torch.sigmoid(self.sink_scratch, out=self.sink_scale)
        self.sink_scale_cast.copy_(self.sink_scale)
        self.output.mul_(self.sink_scale_cast.unsqueeze(-1))
        torch.logaddexp(self.lse, self.sink_f32, out=self.lse)
        return self.output, self.lse


def _capture_and_replay_once(harness: _Rows4GraphHarness) -> torch.cuda.CUDAGraph:
    for _ in range(2):
        harness.run()
    torch.cuda.synchronize(harness.cache_case["cache"].device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        harness.run()
    torch.cuda.synchronize(harness.cache_case["cache"].device)
    return graph


def _assert_changed(out_a: torch.Tensor, out_b: torch.Tensor) -> None:
    changed = float((out_a - out_b).abs().max().item())
    assert changed > 0.0


def test_rows4_prefill_direct_q_replays_under_cuda_graph_with_mutated_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_sm120()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")
    case_a = make_dsv4_rows4_case(rows=4, width=128, compress_ratio=0, seed=311, device=device)
    case_b = make_dsv4_rows4_case(rows=4, width=128, compress_ratio=0, seed=431, device=device)
    harness = _Rows4GraphHarness(
        capacity_rows=4,
        width=128,
        compress_ratio=0,
        cache_case=case_a,
        direct_q=True,
    )
    harness.prepare(case_a)
    try:
        graph = _capture_and_replay_once(harness)
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)

    try:
        graph.replay()
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)
    out_a = harness.output[:4].clone()
    lse_a = harness.lse[:4].clone()
    expected_a, expected_lse_a = dsv4_reference_for_case(case_a, attn_sink=case_a["sink"])

    harness.prepare(case_b)
    try:
        graph.replay()
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)
    out_b = harness.output[:4].clone()
    lse_b = harness.lse[:4].clone()
    expected_b, expected_lse_b = dsv4_reference_for_case(
        case_b,
        attn_sink=case_a["sink"],
        cache_case=case_a,
    )

    assert_dsv4_close(actual=out_a, actual_lse=lse_a, expected=expected_a, expected_lse=expected_lse_a)
    assert_dsv4_close(actual=out_b, actual_lse=lse_b, expected=expected_b, expected_lse=expected_lse_b)
    _assert_changed(out_a, out_b)


def test_rows4_prefill_padded_q_workspace_replays_with_smaller_live_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_sm120()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")
    case_a = make_dsv4_rows4_case(rows=5, width=128, compress_ratio=4, seed=523, device=device)
    case_b = make_dsv4_rows4_case(rows=3, width=128, compress_ratio=4, seed=641, device=device)
    capacity = rows4_capacity(5)
    harness = _Rows4GraphHarness(
        capacity_rows=capacity,
        width=128,
        compress_ratio=4,
        cache_case=case_a,
        direct_q=False,
    )
    harness.prepare(case_a)
    try:
        graph = _capture_and_replay_once(harness)
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)

    try:
        graph.replay()
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)
    out_a = harness.output[:5].clone()
    lse_a = harness.lse[:5].clone()
    expected_a, expected_lse_a = dsv4_reference_for_case(case_a, attn_sink=case_a["sink"])

    harness.prepare(case_b)
    harness.page_ws[3:].fill_(2_147_483_647)
    assert harness.extra_page_ws is not None
    harness.extra_page_ws[3:].fill_(2_147_483_647)
    assert int(harness.active_ws[3:].sum().item()) == 0
    assert int(harness.extra_active_ws[3:].sum().item()) == 0
    try:
        graph.replay()
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)
    out_b = harness.output[:3].clone()
    lse_b = harness.lse[:3].clone()
    expected_b, expected_lse_b = dsv4_reference_for_case(
        case_b,
        attn_sink=case_a["sink"],
        cache_case=case_a,
    )

    assert_dsv4_close(actual=out_a, actual_lse=lse_a, expected=expected_a, expected_lse=expected_lse_a)
    assert_dsv4_close(actual=out_b, actual_lse=lse_b, expected=expected_b, expected_lse=expected_lse_b)
    _assert_changed(out_a[:3], out_b)


def test_rows4_prefill_graph_replay_masks_positive_oob_token_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_sm120()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")
    case_valid = make_dsv4_rows4_case(
        rows=4, width=128, compress_ratio=0, seed=947, device=device
    )
    case_poison = make_dsv4_rows4_case(
        rows=4, width=128, compress_ratio=0, seed=947, device=device
    )
    case_expected = make_dsv4_rows4_case(
        rows=4, width=128, compress_ratio=0, seed=947, device=device
    )
    case_poison["indices"][2, -1] = 2_147_483_647
    case_expected["active"][2] = case_expected["active"][2] - 1
    harness = _Rows4GraphHarness(
        capacity_rows=4,
        width=128,
        compress_ratio=0,
        cache_case=case_valid,
        direct_q=True,
    )
    harness.prepare(case_valid)
    try:
        graph = _capture_and_replay_once(harness)
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)

    harness.prepare(case_poison)
    try:
        graph.replay()
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)
    out = harness.output[:4].clone()
    lse = harness.lse[:4].clone()
    expected, expected_lse = dsv4_reference_for_case(
        case_expected,
        attn_sink=case_valid["sink"],
        cache_case=case_valid,
    )
    assert_dsv4_close(actual=out, actual_lse=lse, expected=expected, expected_lse=expected_lse)
