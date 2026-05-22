from __future__ import annotations

import contextlib
import os

import torch

from b12x.integration import tp_moe
from b12x.integration._silu_dsv4_decode import is_exact_silu_dsv4_case


@contextlib.contextmanager
def _env(name: str, value: str | None):
    old = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def _case(m: int):
    device = "meta"
    return {
        "activation": "silu",
        "a": torch.empty((m, 4096), dtype=torch.bfloat16, device=device),
        "w1_fp4": torch.empty((256, 1024, 2048), dtype=torch.uint8, device=device),
        "w2_fp4": torch.empty((256, 4096, 256), dtype=torch.uint8, device=device),
        "topk_weights": torch.empty((m, 6), dtype=torch.float32, device=device),
        "topk_ids": torch.empty((m, 6), dtype=torch.int32, device=device),
        "a1_gscale": torch.empty((256,), dtype=torch.float32, device=device),
        "a2_gscale": torch.empty((256,), dtype=torch.float32, device=device),
    }


def test_dsv4_silu_direct_gate_default_keeps_production_cap():
    with _env("B12X_DSV4_SILU_DIRECT", "1"), _env("B12X_MOE_DIRECT_MAX_M", None):
        assert is_exact_silu_dsv4_case(**_case(8))
        assert not is_exact_silu_dsv4_case(**_case(9))
        assert not is_exact_silu_dsv4_case(**_case(16))
        assert not is_exact_silu_dsv4_case(**_case(32))
        assert not is_exact_silu_dsv4_case(**_case(64))
        assert not is_exact_silu_dsv4_case(**_case(33))


def test_dsv4_silu_direct_gate_honors_explicit_cap():
    with _env("B12X_DSV4_SILU_DIRECT", "1"), _env("B12X_MOE_DIRECT_MAX_M", "8"):
        assert is_exact_silu_dsv4_case(**_case(8))
        assert not is_exact_silu_dsv4_case(**_case(9))
        assert not is_exact_silu_dsv4_case(**_case(16))


def test_dsv4_silu_direct_gate_allows_every_small_bucket():
    with _env("B12X_DSV4_SILU_DIRECT", "1"), _env("B12X_MOE_DIRECT_MAX_M", "32"):
        for m in range(1, 33):
            assert is_exact_silu_dsv4_case(**_case(m))
        assert is_exact_silu_dsv4_case(**_case(9))
        assert is_exact_silu_dsv4_case(**_case(13))
        assert is_exact_silu_dsv4_case(**_case(16))
        assert is_exact_silu_dsv4_case(**_case(24))
        assert is_exact_silu_dsv4_case(**_case(32))


def test_dsv4_deepgemm_schedule_telemetry_records_sm120_translation():
    tp_moe.clear_tp_moe_caches()
    with _env("B12X_DSV4_DYNAMIC_PUBLISH_POLICY", None), _env(
        "B12X_DSV4_DYNAMIC_TASK_ORDER", None
    ):
        tp_moe._record_dsv4_deepgemm_schedule(
            backend="b12x_dynamic",
            m=16,
            E=256,
            k=4096,
            n=512,
            num_topk=6,
            quant_mode="nvfp4",
            activation="silu",
            tile_m=128,
            tile_n=128,
            physical_tiles_capacity=256,
            task_capacity=1024,
            publish_policy="deferred",
        )

    counters = tp_moe.get_tp_moe_debug_counters()
    schedule = counters["dsv4_deepgemm_last_schedule"]

    assert counters["dsv4_deepgemm_schedule_hits"] == 1
    assert schedule["backend"] == "b12x_dynamic"
    assert schedule["routed_rows"] == 96
    assert schedule["expected_rows_per_expert"] == 96 / 256
    assert schedule["active_expert_upper_bound"] == 96
    assert schedule["sm120_tile_m"] == 128
    assert schedule["deepgemm_block_m_recommendation"] == 16
    assert schedule["publish_policy"] == "deferred"
    assert schedule["task_order_policy"] == "expert_wave"


def test_dsv4_deepgemm_full_tile_policy_selects_producer_ready_order():
    with _env("B12X_DSV4_DYNAMIC_PUBLISH_POLICY", "full_tile"), _env(
        "B12X_DSV4_DYNAMIC_TASK_ORDER", None
    ):
        assert tp_moe._dsv4_deepgemm_publish_policy() == "full_tile"
        assert tp_moe._dsv4_deepgemm_task_order_policy() == "producer_ready"


def test_dsv4_prefill_megamoe_policy_is_opt_in_and_large_m_only():
    with _env("B12X_DSV4_DYNAMIC_PUBLISH_POLICY", None), _env(
        "B12X_DSV4_PREFILL_MEGAMOE", None
    ), _env("B12X_DSV4_PREFILL_MEGAMOE_MIN_M", None):
        assert (
            tp_moe._dynamic_publish_policy_for_shape(
                m=2048,
                quant_mode="nvfp4",
                activation="silu",
                E=256,
                k=4096,
                n=512,
                num_topk=6,
            )
            == "deferred"
        )

    with _env("B12X_DSV4_DYNAMIC_PUBLISH_POLICY", None), _env(
        "B12X_DSV4_PREFILL_MEGAMOE", "1"
    ), _env("B12X_DSV4_PREFILL_MEGAMOE_MIN_M", "256"):
        assert (
            tp_moe._dynamic_publish_policy_for_shape(
                m=64,
                quant_mode="nvfp4",
                activation="silu",
                E=256,
                k=4096,
                n=512,
                num_topk=6,
            )
            == "deferred"
        )
        assert (
            tp_moe._dynamic_publish_policy_for_shape(
                m=256,
                quant_mode="nvfp4",
                activation="silu",
                E=256,
                k=4096,
                n=512,
                num_topk=6,
            )
            == "full_tile"
        )
        assert (
            tp_moe._dynamic_publish_policy_for_shape(
                m=2048,
                quant_mode="nvfp4",
                activation="relu2",
                E=256,
                k=4096,
                n=512,
                num_topk=6,
            )
            == "deferred"
        )


def test_dsv4_prefill_megamoe_policy_respects_explicit_override():
    with _env("B12X_DSV4_PREFILL_MEGAMOE", "1"), _env(
        "B12X_DSV4_DYNAMIC_PUBLISH_POLICY", "deferred"
    ):
        assert (
            tp_moe._dynamic_publish_policy_for_shape(
                m=2048,
                quant_mode="nvfp4",
                activation="silu",
                E=256,
                k=4096,
                n=512,
                num_topk=6,
            )
            == "deferred"
        )


def test_dsv4_prefill_megamoe_prewarm_tokens_default_and_override():
    with _env("B12X_DSV4_PREFILL_MEGAMOE", None), _env(
        "B12X_DSV4_PREFILL_MEGAMOE_PREWARM_TOKENS", None
    ):
        assert tp_moe._dsv4_prefill_megamoe_prewarm_tokens() == ()

    with _env("B12X_DSV4_PREFILL_MEGAMOE", "1"), _env(
        "B12X_DSV4_PREFILL_MEGAMOE_PREWARM_TOKENS", None
    ):
        assert tp_moe._dsv4_prefill_megamoe_prewarm_tokens() == (
            256,
            512,
            1024,
            2048,
        )

    with _env("B12X_DSV4_PREFILL_MEGAMOE", "1"), _env(
        "B12X_DSV4_PREFILL_MEGAMOE_PREWARM_TOKENS", "1024;512,1024"
    ):
        assert tp_moe._dsv4_prefill_megamoe_prewarm_tokens() == (512, 1024)
