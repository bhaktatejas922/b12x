from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from .dsv4_rows4_test_utils import (
    assert_dsv4_close,
    case_to_sglang_indices,
    dsv4_reference_for_case,
    make_dsv4_rows4_case,
    skip_if_known_rows4_compile_failure,
)
from .helpers import require_sm120


_SGLANG_PYTHON_ROOT = Path(
    os.environ.get(
        "B12X_SGLANG_PYTHON_ROOT",
        Path(__file__).resolve().parents[2] / "sglang" / "python",
    )
)


def _import_sglang_dsv4_backend():
    if not _SGLANG_PYTHON_ROOT.exists():
        pytest.skip(f"sglang sources not found at {_SGLANG_PYTHON_ROOT}")
    root = str(_SGLANG_PYTHON_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    for name, module in list(sys.modules.items()):
        if name == "sglang" or name.startswith("sglang."):
            module_file = getattr(module, "__file__", "") or ""
            if module_file and not module_file.startswith(root):
                sys.modules.pop(name, None)
    try:
        return importlib.import_module("sglang.srt.layers.attention.deepseek_v4_backend")
    except Exception as exc:  # pragma: no cover - environment-dependent import path
        pytest.skip(f"unable to import sglang DeepSeek V4 backend: {exc}")


class _FakeCudaTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        ndim: int | None = None,
        dtype: torch.dtype = torch.int32,
        contiguous: bool = True,
        sliced: "_FakeCudaTensor | None" = None,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape) if ndim is None else ndim
        self.dtype = dtype
        self.is_cuda = True
        self._contiguous = contiguous
        self._sliced = sliced

    def is_contiguous(self) -> bool:
        return self._contiguous

    def __getitem__(self, key):
        del key
        if self._sliced is not None:
            return self._sliced
        if self.ndim == 3:
            return _FakeCudaTensor((self.shape[0], self.shape[2]), contiguous=self._contiguous)
        return self


def _make_backend(module):
    backend = object.__new__(module.DeepseekV4AttnBackend)
    backend.softmax_scale = 512**-0.5
    backend._rows4_prefill_workspace = {}
    return backend


def _forward_batch(module, mode=None, rows: int = 4):
    return SimpleNamespace(
        forward_mode=module.ForwardMode.EXTEND if mode is None else mode,
        extend_num_tokens=rows,
    )


def _clear_routes(module) -> None:
    with module._B12X_DSV4_PREFILL_ROWS4_TRACE_LOCK:
        module._B12X_DSV4_PREFILL_ROWS4_ROUTE_COUNTS.clear()


def _routes(module) -> dict[str, int]:
    return module.get_b12x_dsv4_mla_debug_counters()["prefill_rows4_routes"]


def _base_call_kwargs(module, *, rows: int = 4, heads: int = 64) -> dict[str, object]:
    page_2d = _FakeCudaTensor((rows, 128), contiguous=True)
    indices = _FakeCudaTensor((rows, 1, 128), contiguous=True, sliced=page_2d)
    active = _FakeCudaTensor((rows,), ndim=1, contiguous=True)
    return {
        "q": torch.zeros((rows, 1, heads, 512), dtype=torch.bfloat16),
        "swa_k_cache": torch.empty((1,), dtype=torch.uint8),
        "swa_page_indices": indices,
        "swa_topk_lengths": active,
        "attn_sink": torch.zeros((heads,), dtype=torch.float32),
        "compress_ratio": 0,
        "forward_batch": _forward_batch(module, rows=rows),
        "extra_k_cache": None,
        "extra_indices": None,
        "extra_topk_lengths": None,
    }


def test_rows4_prefill_kernel_rows_uses_1024_bucket() -> None:
    module = _import_sglang_dsv4_backend()

    assert module._rows4_prefill_kernel_rows(1) == 4
    assert module._rows4_prefill_kernel_rows(4) == 4
    assert module._rows4_prefill_kernel_rows(1024) == 1024
    assert module._rows4_prefill_kernel_rows(1028) == 2048
    assert module._rows4_prefill_kernel_rows(1038) == 2048


def test_rows4_prefill_disabled_returns_none_without_route_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _import_sglang_dsv4_backend()
    _clear_routes(module)
    monkeypatch.delenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", raising=False)
    backend = _make_backend(module)

    assert backend._try_run_b12x_rows4_prefill_direct(**_base_call_kwargs(module)) is None
    assert _routes(module) == {}


def test_rows4_prefill_records_shape_and_dtype_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")
    backend = _make_backend(module)

    _clear_routes(module)
    kwargs = _base_call_kwargs(module, rows=1)
    kwargs["q"] = torch.zeros((1, 1, 63, 512), dtype=torch.bfloat16)
    assert backend._try_run_b12x_rows4_prefill_direct(**kwargs) is None
    assert _routes(module) == {"fallback_shape": 1}

    _clear_routes(module)
    kwargs = _base_call_kwargs(module, rows=1)
    kwargs["swa_page_indices"] = torch.zeros((1, 1, 128), dtype=torch.int64)
    kwargs["swa_topk_lengths"] = torch.ones((1,), dtype=torch.int32)
    assert backend._try_run_b12x_rows4_prefill_direct(**kwargs) is None
    assert _routes(module) == {"fallback_main_indices_dtype": 1}

    _clear_routes(module)
    kwargs = _base_call_kwargs(module, rows=1, heads=16)
    kwargs["attn_sink"] = torch.zeros((15,), dtype=torch.float32)
    assert backend._try_run_b12x_rows4_prefill_direct(**kwargs) is None
    assert _routes(module) == {"fallback_shape": 1}


def test_rows4_prefill_records_metadata_and_extra_tier_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")
    backend = _make_backend(module)

    _clear_routes(module)
    page_2d = _FakeCudaTensor((4, 128), contiguous=False)
    kwargs = _base_call_kwargs(module)
    kwargs["swa_page_indices"] = _FakeCudaTensor((4, 1, 128), sliced=page_2d)
    assert backend._try_run_b12x_rows4_prefill_direct(**kwargs) is None
    assert _routes(module) == {"fallback_main_noncontiguous": 1}

    _clear_routes(module)
    kwargs = _base_call_kwargs(module)
    kwargs["compress_ratio"] = 4
    monkeypatch.delenv("B12X_MLA_DECODE_CUTE_ALLOW_EXTRA", raising=False)
    assert backend._try_run_b12x_rows4_prefill_direct(**kwargs) is None
    assert _routes(module) == {"fallback_extra_disabled": 1}

    _clear_routes(module)
    kwargs = _base_call_kwargs(module)
    kwargs["compress_ratio"] = 4
    monkeypatch.setenv("B12X_MLA_DECODE_CUTE_ALLOW_EXTRA", "1")
    assert backend._try_run_b12x_rows4_prefill_direct(**kwargs) is None
    assert _routes(module) == {"fallback_extra_missing": 1}


def test_rows4_prefill_records_capture_workspace_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")
    _clear_routes(module)
    backend = _make_backend(module)
    backend._get_rows4_prefill_workspace = lambda **_kwargs: None
    monkeypatch.setattr(module, "_b12x_dsv4_mla_capturing", lambda: True)

    assert backend._try_run_b12x_rows4_prefill_direct(**_base_call_kwargs(module)) is None
    assert _routes(module) == {"fallback_workspace_capture_miss": 1}


@pytest.mark.parametrize(
    ("mode_name", "allow_env"),
    [
        ("TARGET_VERIFY", "B12X_MLA_DSV4_ALLOW_TARGET_VERIFY"),
        ("DRAFT_EXTEND", "B12X_MLA_DSV4_ALLOW_DRAFT_EXTEND"),
        ("DRAFT_EXTEND_V2", "B12X_MLA_DSV4_ALLOW_DRAFT_EXTEND"),
    ],
)
def test_rows4_prefill_speculative_modes_require_matching_flag(
    monkeypatch: pytest.MonkeyPatch,
    mode_name: str,
    allow_env: str,
) -> None:
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")
    monkeypatch.delenv("B12X_MLA_DSV4_ALLOW_TARGET_VERIFY", raising=False)
    monkeypatch.delenv("B12X_MLA_DSV4_ALLOW_DRAFT_EXTEND", raising=False)
    _clear_routes(module)
    backend = _make_backend(module)
    kwargs = _base_call_kwargs(module)
    kwargs["forward_batch"] = _forward_batch(module, mode=getattr(module.ForwardMode, mode_name))

    assert backend._try_run_b12x_rows4_prefill_direct(**kwargs) is None
    assert _routes(module) == {"fallback_mode_not_allowed": 1}

    monkeypatch.setenv(allow_env, "1")
    _clear_routes(module)
    kwargs = _base_call_kwargs(module, rows=1)
    kwargs["q"] = torch.zeros((1, 1, 63, 512), dtype=torch.bfloat16)
    kwargs["forward_batch"] = _forward_batch(module, mode=getattr(module.ForwardMode, mode_name))

    assert backend._try_run_b12x_rows4_prefill_direct(**kwargs) is None
    assert _routes(module) == {"fallback_shape": 1}


def _decode_reject_kwargs(module, *, rows: int = 32, mode=None) -> dict[str, object]:
    return {
        "q": torch.zeros((rows, 1, 64, 512), dtype=torch.bfloat16),
        "k_cache": torch.empty((1, 128, 1, 584), dtype=torch.uint8),
        "indices": torch.zeros((rows, 1, 128), dtype=torch.int32),
        "extra_k_cache": None,
        "extra_indices": None,
        "extra_topk_lengths": None,
        "head_dim_v": 512,
        "is_fp8_kvcache": True,
        "compress_ratio": 0,
        "forward_batch": _forward_batch(
            module,
            mode=module.ForwardMode.DRAFT_EXTEND_V2 if mode is None else mode,
            rows=rows,
        ),
        "is_draft_worker": True,
    }


def test_mla_decode_target_only_does_not_override_enabled_draft_extend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_CUTE", "1")
    monkeypatch.setenv("B12X_MLA_DSV4_ALLOW_DRAFT_EXTEND", "1")
    monkeypatch.delenv("B12X_MLA_DEBUG_QK_BF16", raising=False)

    reason = module._b12x_dsv4_mla_decode_reject_reason(
        **_decode_reject_kwargs(module)
    )

    assert reason is None
    assert module._b12x_dsv4_mla_use_bf16_qk(
        is_draft_worker=True,
        compress_ratio=0,
    )


def test_mla_decode_rejects_draft_worker_without_explicit_draft_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_CUTE", "1")
    monkeypatch.delenv("B12X_MLA_DSV4_ALLOW_DRAFT_EXTEND", raising=False)

    reason = module._b12x_dsv4_mla_decode_reject_reason(
        **_decode_reject_kwargs(module)
    )

    assert reason == "reject_draft_worker"


def test_mla_decode_auto_uses_bf16_qk_for_extra_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_CUTE", "1")
    monkeypatch.setenv("B12X_MLA_DSV4_ALLOW_TARGET_VERIFY", "1")
    monkeypatch.setenv("B12X_MLA_DECODE_CUTE_ALLOW_EXTRA", "1")
    monkeypatch.delenv("B12X_MLA_DEBUG_QK_BF16", raising=False)
    rows = 32
    kwargs = _decode_reject_kwargs(
        module,
        rows=rows,
        mode=module.ForwardMode.TARGET_VERIFY,
    )
    kwargs.update(
        {
            "compress_ratio": 4,
            "is_draft_worker": False,
            "extra_k_cache": torch.empty((1, 64, 1, 584), dtype=torch.uint8),
            "extra_indices": torch.zeros((rows, 1, 512), dtype=torch.int32),
            "extra_topk_lengths": torch.ones((rows,), dtype=torch.int32),
        }
    )

    reason = module._b12x_dsv4_mla_decode_reject_reason(**kwargs)

    assert reason is None
    assert module._b12x_dsv4_mla_use_bf16_qk(
        is_draft_worker=False,
        compress_ratio=4,
    )


@pytest.mark.parametrize(
    ("rows", "compress_ratio", "expected_q_route"),
    [(4, 0, "rows4_direct_q_cr0"), (5, 4, "rows4_q_ws_cr4"), (5, 128, "rows4_q_ws_cr128")],
)
def test_rows4_prefill_extend_routes_on_sm120(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    compress_ratio: int,
    expected_q_route: str,
) -> None:
    device = require_sm120()
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")
    if compress_ratio != 0:
        monkeypatch.setenv("B12X_MLA_DECODE_CUTE_ALLOW_EXTRA", "1")
    _clear_routes(module)
    backend = _make_backend(module)
    case = make_dsv4_rows4_case(
        rows=rows,
        width=128,
        compress_ratio=compress_ratio,
        seed=20260517 + rows + compress_ratio,
        device=device,
    )
    metadata = case_to_sglang_indices(case)

    try:
        out = backend._try_run_b12x_rows4_prefill_direct(
            q=case["q"],
            swa_k_cache=case["cache"],
            swa_page_indices=metadata["swa_page_indices"],
            swa_topk_lengths=metadata["swa_topk_lengths"],
            attn_sink=case["sink"],
            compress_ratio=compress_ratio,
            forward_batch=_forward_batch(module, rows=rows),
            extra_k_cache=case.get("extra_cache"),
            extra_indices=metadata["extra_indices"],
            extra_topk_lengths=metadata["extra_topk_lengths"],
        )
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)

    assert out is not None
    assert out.shape == (rows, 64, 512)
    expected, expected_lse = dsv4_reference_for_case(case)
    assert_dsv4_close(
        actual=out,
        actual_lse=backend._rows4_prefill_workspace[
            (
                "rows4_prefill",
                module.ForwardMode.EXTEND,
                compress_ratio,
                128,
                0 if compress_ratio == 0 else (512 if compress_ratio == 4 else 320),
                "direct_q" if rows == 4 else "q_ws",
            )
        ].lse[:rows],
        expected=expected,
        expected_lse=expected_lse,
    )
    routes = _routes(module)
    assert routes[f"rows4_kernel_cr{compress_ratio}"] == 1
    assert routes[expected_q_route] == 1


@pytest.mark.parametrize(
    ("mode_name", "allow_env"),
    [
        ("TARGET_VERIFY", "B12X_MLA_DSV4_ALLOW_TARGET_VERIFY"),
        ("DRAFT_EXTEND", "B12X_MLA_DSV4_ALLOW_DRAFT_EXTEND"),
        ("DRAFT_EXTEND_V2", "B12X_MLA_DSV4_ALLOW_DRAFT_EXTEND"),
    ],
)
def test_rows4_prefill_speculative_modes_route_on_sm120(
    monkeypatch: pytest.MonkeyPatch,
    mode_name: str,
    allow_env: str,
) -> None:
    device = require_sm120()
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")
    monkeypatch.setenv(allow_env, "1")
    _clear_routes(module)
    backend = _make_backend(module)
    rows = 5
    case = make_dsv4_rows4_case(
        rows=rows,
        width=128,
        compress_ratio=0,
        seed=20260520 + rows,
        device=device,
    )
    metadata = case_to_sglang_indices(case)

    try:
        out = backend._try_run_b12x_rows4_prefill_direct(
            q=case["q"],
            swa_k_cache=case["cache"],
            swa_page_indices=metadata["swa_page_indices"],
            swa_topk_lengths=metadata["swa_topk_lengths"],
            attn_sink=case["sink"],
            compress_ratio=0,
            forward_batch=_forward_batch(
                module,
                mode=getattr(module.ForwardMode, mode_name),
                rows=rows,
            ),
            extra_k_cache=None,
            extra_indices=None,
            extra_topk_lengths=None,
        )
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)

    assert out is not None
    expected, expected_lse = dsv4_reference_for_case(case)
    ws = backend._rows4_prefill_workspace[
        ("rows4_prefill", getattr(module.ForwardMode, mode_name), 0, 128, 0, "q_ws")
    ]
    assert_dsv4_close(
        actual=out,
        actual_lse=ws.lse[:rows],
        expected=expected,
        expected_lse=expected_lse,
    )
    routes = _routes(module)
    assert routes["rows4_kernel_cr0"] == 1
    assert routes["rows4_q_ws_cr0"] == 1


@pytest.mark.parametrize(
    ("compress_ratio", "extra_width"),
    [(0, 0), (4, 512), (128, 320)],
)
def test_rows4_prefill_uses_direct_q_for_graph_padded_live_rows(
    monkeypatch: pytest.MonkeyPatch,
    compress_ratio: int,
    extra_width: int,
) -> None:
    device = require_sm120()
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")
    if compress_ratio != 0:
        monkeypatch.setenv("B12X_MLA_DECODE_CUTE_ALLOW_EXTRA", "1")
    _clear_routes(module)
    backend = _make_backend(module)
    raw_rows = 8
    live_rows = 5
    case = make_dsv4_rows4_case(
        rows=raw_rows,
        width=128,
        compress_ratio=compress_ratio,
        seed=20260520 + raw_rows + live_rows + compress_ratio,
        device=device,
    )
    case["active"][live_rows:] = 0
    if "extra_active" in case:
        case["extra_active"][live_rows:] = 0
    metadata = case_to_sglang_indices(case)

    try:
        out = backend._try_run_b12x_rows4_prefill_direct(
            q=case["q"],
            swa_k_cache=case["cache"],
            swa_page_indices=metadata["swa_page_indices"],
            swa_topk_lengths=metadata["swa_topk_lengths"],
            attn_sink=case["sink"],
            compress_ratio=compress_ratio,
            forward_batch=_forward_batch(module, rows=live_rows),
            extra_k_cache=case.get("extra_cache"),
            extra_indices=metadata["extra_indices"],
            extra_topk_lengths=metadata["extra_topk_lengths"],
        )
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)

    assert out is not None
    expected, expected_lse = dsv4_reference_for_case(case)
    ws = backend._rows4_prefill_workspace[
        (
            "rows4_prefill",
            module.ForwardMode.EXTEND,
            compress_ratio,
            128,
            extra_width,
            "direct_q",
        )
    ]
    assert ws.q_ws is None
    assert_dsv4_close(
        actual=out[:live_rows],
        actual_lse=ws.lse[:live_rows],
        expected=expected[:live_rows],
        expected_lse=expected_lse[:live_rows],
    )
    routes = _routes(module)
    assert routes[f"rows4_kernel_cr{compress_ratio}"] == 1
    assert routes[f"rows4_direct_q_cr{compress_ratio}"] == 1


def test_rows4_prefill_q_workspace_copies_only_live_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_sm120()
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")
    _clear_routes(module)
    backend = _make_backend(module)
    raw_rows = 5
    live_rows = 3
    case = make_dsv4_rows4_case(
        rows=raw_rows,
        width=128,
        compress_ratio=0,
        seed=20260521 + raw_rows + live_rows,
        device=device,
    )
    case["q"][live_rows:] = 4096
    case["active"][live_rows:] = 0
    metadata = case_to_sglang_indices(case)

    try:
        out = backend._try_run_b12x_rows4_prefill_direct(
            q=case["q"],
            swa_k_cache=case["cache"],
            swa_page_indices=metadata["swa_page_indices"],
            swa_topk_lengths=metadata["swa_topk_lengths"],
            attn_sink=case["sink"],
            compress_ratio=0,
            forward_batch=_forward_batch(module, rows=live_rows),
            extra_k_cache=None,
            extra_indices=None,
            extra_topk_lengths=None,
        )
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)

    assert out is not None
    expected, expected_lse = dsv4_reference_for_case(case)
    ws = backend._rows4_prefill_workspace[
        ("rows4_prefill", module.ForwardMode.EXTEND, 0, 128, 0, "q_ws")
    ]
    assert ws.q_ws is not None
    assert torch.count_nonzero(ws.q_ws[live_rows:raw_rows]).item() == 0
    assert_dsv4_close(
        actual=out[:live_rows],
        actual_lse=ws.lse[:live_rows],
        expected=expected[:live_rows],
        expected_lse=expected_lse[:live_rows],
    )
    routes = _routes(module)
    assert routes["rows4_kernel_cr0"] == 1
    assert routes["rows4_q_ws_cr0"] == 1


def test_rows4_prefill_routes_local_heads_on_sm120(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_sm120()
    module = _import_sglang_dsv4_backend()
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT", "1")
    monkeypatch.setenv("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "1")
    monkeypatch.setenv("B12X_MLA_DECODE_CUTE_ALLOW_EXTRA", "1")
    _clear_routes(module)
    backend = _make_backend(module)
    case = make_dsv4_rows4_case(
        rows=4,
        width=128,
        compress_ratio=4,
        seed=20260518,
        device=device,
    )
    metadata = case_to_sglang_indices(case)

    try:
        out = backend._try_run_b12x_rows4_prefill_direct(
            q=case["q"][:, :, 16:32, :],
            swa_k_cache=case["cache"],
            swa_page_indices=metadata["swa_page_indices"],
            swa_topk_lengths=metadata["swa_topk_lengths"],
            attn_sink=case["sink"][16:32],
            compress_ratio=4,
            forward_batch=_forward_batch(module, rows=4),
            extra_k_cache=case["extra_cache"],
            extra_indices=metadata["extra_indices"],
            extra_topk_lengths=metadata["extra_topk_lengths"],
        )
    except Exception as exc:
        skip_if_known_rows4_compile_failure(exc)
    torch.cuda.synchronize(device)

    assert out is not None
    assert out.shape == (4, 16, 512)
    routes = _routes(module)
    assert routes["rows4_kernel_cr4"] == 1
    assert routes["rows4_q_ws_cr4"] == 1
