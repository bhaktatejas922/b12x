from __future__ import annotations

import torch

from b12x.moe.fused.dsv4_grouped_silu_current import (
    DSV4_CURRENT_EXPERTS,
    DSV4_CURRENT_TOPK,
    make_grouped_route_plan,
)


def test_current_grouped_route_plan_preserves_expert_rows_m16() -> None:
    tokens = 16
    ids = (
        torch.arange(tokens * DSV4_CURRENT_TOPK, dtype=torch.int32)
        .reshape(tokens, DSV4_CURRENT_TOPK)
        .remainder(DSV4_CURRENT_EXPERTS)
    )
    weights = torch.arange(tokens * DSV4_CURRENT_TOPK, dtype=torch.float32).reshape(
        tokens, DSV4_CURRENT_TOPK
    )

    plan = make_grouped_route_plan(ids, weights)

    assert plan.active_expert_count == DSV4_CURRENT_EXPERTS
    assert plan.max_rows == tokens * DSV4_CURRENT_TOPK
    assert torch.equal(plan.row_counts[: tokens * DSV4_CURRENT_TOPK], torch.ones(tokens * DSV4_CURRENT_TOPK, dtype=torch.int32))
    assert int(plan.row_counts[tokens * DSV4_CURRENT_TOPK :].sum().item()) == 0
    for pair_idx in range(tokens * DSV4_CURRENT_TOPK):
        expert = int(ids.reshape(-1)[pair_idx].item())
        assert int(plan.token_map[expert, 0].item()) == pair_idx // DSV4_CURRENT_TOPK
        assert float(plan.token_weights[expert, 0].item()) == float(pair_idx)


def test_current_grouped_route_plan_handles_repeated_experts() -> None:
    ids = torch.tensor(
        [
            [7, 7, 7, 8, 8, 9],
            [7, 9, 9, 9, 10, 10],
        ],
        dtype=torch.int32,
    )
    weights = torch.arange(ids.numel(), dtype=torch.float32).reshape_as(ids)

    plan = make_grouped_route_plan(ids, weights)

    assert int(plan.row_counts[7].item()) == 4
    assert int(plan.row_counts[8].item()) == 2
    assert int(plan.row_counts[9].item()) == 4
    assert int(plan.row_counts[10].item()) == 2
    assert plan.token_map[7, :4].tolist() == [0, 0, 0, 1]
    assert plan.token_map[8, :2].tolist() == [0, 0]
    assert plan.token_map[9, :4].tolist() == [0, 1, 1, 1]
    assert plan.token_map[10, :2].tolist() == [1, 1]
    assert plan.token_weights[7, :4].tolist() == [0.0, 1.0, 2.0, 6.0]
