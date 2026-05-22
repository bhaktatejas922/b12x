from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_patch_module():
    module_name = "_test_dsv4_sparse_mla_decode_patch"
    if module_name in sys.modules:
        return sys.modules[module_name]

    module_path = (
        Path(__file__).resolve().parents[1]
        / "b12x"
        / "integration"
        / "dsv4_sparse_mla_decode_patch.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


patch = _load_patch_module()


@pytest.fixture(autouse=True)
def _clear_prewarm_env(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "CUDA_GRAPH_BS",
        "CUDA_GRAPH_MAX_BS",
        "MAX_RUNNING_REQUESTS",
        "SPECULATIVE_NUM_DRAFT_TOKENS",
        "B12X_MLA_DECODE_CUTE_PREWARM_ROWS",
        "B12X_MLA_DECODE_CUTE_PREWARM_HEADS",
        "B12X_MLA_DSV4_ALLOW_TARGET_VERIFY",
        "B12X_MLA_DSV4_ALLOW_DRAFT_EXTEND",
        "B12X_MLA_DSV4_ALLOW_DRAFT_DECODE",
        "B12X_MLA_DSV4_PREFILL_PREWARM_ROWS",
        "B12X_MLA_DSV4_PREFILL_PREWARM_HEADS",
        "B12X_MLA_DSV4_PREFILL_ROWS4_UNION",
        "B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT",
        "B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION",
    ):
        monkeypatch.delenv(name, raising=False)


def test_decode_prewarm_uses_graph_buckets_not_prefill_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_GRAPH_BS", "1,2,4,8,16,24")
    monkeypatch.setenv("CUDA_GRAPH_MAX_BS", "24")
    monkeypatch.setenv("MAX_RUNNING_REQUESTS", "24")
    monkeypatch.setenv("SPECULATIVE_NUM_DRAFT_TOKENS", "4")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_PREWARM_ROWS", "512,1024,2048,4096")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_PREWARM_HEADS", "16")

    decode_specs = patch._decode_prewarm_specs()
    prefill_specs = patch._prefill_prewarm_specs()

    assert decode_specs == ((4, 64), (8, 64), (16, 64), (32, 64), (64, 64), (96, 64))
    assert prefill_specs == ((512, 16), (1024, 16), (2048, 16), (4096, 16))
    assert not any(rows >= 512 for rows, _ in decode_specs)


def test_decode_prewarm_accepts_shell_style_graph_bucket_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_GRAPH_BS", "1 2 4 8 16 24 32")
    monkeypatch.setenv("CUDA_GRAPH_MAX_BS", "32")
    monkeypatch.setenv("MAX_RUNNING_REQUESTS", "32")
    monkeypatch.setenv("SPECULATIVE_NUM_DRAFT_TOKENS", "4")

    assert patch._default_cuda_graph_bs() == (1, 2, 4, 8, 16, 24, 32)
    assert patch._decode_prewarm_specs() == (
        (4, 64),
        (8, 64),
        (16, 64),
        (32, 64),
        (64, 64),
        (96, 64),
        (128, 64),
    )


def test_legacy_prewarm_specs_alias_keeps_decode_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_GRAPH_BS", "8,24")
    monkeypatch.setenv("SPECULATIVE_NUM_DRAFT_TOKENS", "4")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_PREWARM_ROWS", "4096")

    assert patch._prewarm_specs() == ((32, 64), (96, 64))


def test_draft_decode_opt_in_adds_raw_decode_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_GRAPH_BS", "8,24")
    monkeypatch.setenv("SPECULATIVE_NUM_DRAFT_TOKENS", "4")
    monkeypatch.setenv("B12X_MLA_DSV4_ALLOW_DRAFT_DECODE", "1")

    assert patch._decode_prewarm_specs() == (
        (8, 64),
        (24, 64),
        (32, 64),
        (96, 64),
    )


def test_rows4_prefill_integration_sets_internal_union_kernel_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_UNION", "1")

    patch._prepare_prefill_rows4_union_runtime()

    assert patch.os.environ["B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION"] == "1"


def test_rows4_prefill_direct_enables_dispatch_and_internal_union(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")

    patch._prepare_prefill_rows4_union_runtime()

    assert patch._prefill_rows4_dispatch_enabled()
    assert patch.os.environ["B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION"] == "1"


def test_rows4_prefill_conflicting_internal_union_flag_fails_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_UNION", "1")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "0")

    with pytest.raises(ValueError, match="PREFILL_MULTIQ4_UNION=1"):
        patch._prepare_prefill_rows4_union_runtime()
