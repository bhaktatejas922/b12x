from __future__ import annotations

import contextlib
import os

import torch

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
