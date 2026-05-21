from __future__ import annotations

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_ar_module():
    module_name = "_test_dsv4_allreduce_patch"
    if module_name in sys.modules:
        return sys.modules[module_name]

    pcie_module_name = "b12x.distributed.pcie_oneshot"
    previous_pcie_module = sys.modules.get(pcie_module_name)
    if previous_pcie_module is None:
        pcie_stub = type(sys)(pcie_module_name)
        pcie_stub.PCIeOneshotAllReduce = object
        pcie_stub.SUPPORTED_WORLD_SIZES = (2, 4, 6, 8)
        sys.modules[pcie_module_name] = pcie_stub

    spec = importlib.util.spec_from_file_location(
        module_name,
        Path(__file__).resolve().parents[1] / "b12x" / "integration" / "dsv4_allreduce_patch.py",
    )
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    try:
        spec.loader.exec_module(module)
    finally:
        if previous_pcie_module is None:
            sys.modules.pop(pcie_module_name, None)
    return module


ar = _load_ar_module()


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.bfloat16,
        device_type: str = "cuda",
        contiguous: bool = True,
        element_size: int = 2,
    ):
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type)
        self._contiguous = contiguous
        self._element_size = element_size

    def is_contiguous(self) -> bool:
        return self._contiguous

    def element_size(self) -> int:
        return self._element_size


@pytest.fixture(autouse=True)
def _clear_ar_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("B12X_PCIE_AR_ALLOW_T64", raising=False)
    monkeypatch.delenv("B12X_PCIE_AR_MAX_TOKENS", raising=False)
    monkeypatch.delenv("B12X_PCIE_AR_PREWARM_SHAPES", raising=False)
    monkeypatch.delenv("B12X_PCIE_AR_END_BARRIER", raising=False)


@pytest.mark.parametrize("tokens", [1, 4, 5, 8, 16, 32])
def test_fast_path_keeps_verified_small_t_buckets(tokens: int) -> None:
    assert ar._is_fast_path(_FakeTensor((tokens, 4096)))


@pytest.mark.parametrize("tokens", [40, 48, 56, 64, 96, 128, 160, 192, 224, 256])
def test_fast_path_keeps_eagle_graph_rows_by_default(tokens: int) -> None:
    assert ar._is_fast_path(_FakeTensor((tokens, 4096)))


def test_max_tokens_env_can_narrow_but_not_broaden_past_production_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_PCIE_AR_MAX_TOKENS", "8")
    assert ar._is_fast_path(_FakeTensor((8, 4096)))
    assert not ar._is_fast_path(_FakeTensor((16, 4096)))

    monkeypatch.setenv("B12X_PCIE_AR_MAX_TOKENS", "64")
    assert ar._is_fast_path(_FakeTensor((64, 4096)))
    assert not ar._is_fast_path(_FakeTensor((96, 4096)))

    monkeypatch.setenv("B12X_PCIE_AR_MAX_TOKENS", "512")
    assert ar._is_fast_path(_FakeTensor((256, 4096)))
    assert not ar._is_fast_path(_FakeTensor((320, 4096)))


def test_t64_opt_in_is_backward_compatible_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("B12X_PCIE_AR_ALLOW_T64", "1")
    for tokens in (40, 48, 56, 64):
        assert ar._is_fast_path(_FakeTensor((tokens, 4096)))


def test_fast_path_rejects_non_dsv4_shapes_and_dtypes() -> None:
    assert not ar._is_fast_path(_FakeTensor((32, 2048)))
    assert not ar._is_fast_path(_FakeTensor((32, 4096), dtype=torch.float16))
    assert not ar._is_fast_path(_FakeTensor((32, 4096), device_type="cpu"))
    assert not ar._is_fast_path(_FakeTensor((32, 4096), contiguous=False))


def test_capture_prewarm_shapes_filter_to_fast_path() -> None:
    shapes = ar._capture_prewarm_shapes("4,4096;32,4096;64,4096;1,2048;bad")
    assert (1, 2048) not in shapes
    for shape in ((1, 4096), (4, 4096), (32, 4096), (64, 4096), (96, 4096), (256, 4096)):
        assert shape in shapes


def test_default_capture_prewarm_includes_eagle_rows_through_t256() -> None:
    shapes = ar._capture_prewarm_shapes(None)
    for shape in ((32, 4096), (40, 4096), (64, 4096), (96, 4096), (128, 4096), (256, 4096)):
        assert shape in shapes
    assert (320, 4096) not in shapes


def test_t64_opt_in_capture_prewarm_includes_profile_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("B12X_PCIE_AR_ALLOW_T64", "1")
    monkeypatch.setenv("B12X_PCIE_AR_MAX_TOKENS", "64")
    shapes = ar._capture_prewarm_shapes(None)
    for shape in ((40, 4096), (48, 4096), (56, 4096), (64, 4096)):
        assert shape in shapes


def test_end_barrier_is_enabled_by_default_and_can_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ar._end_barrier_enabled()
    monkeypatch.setenv("B12X_PCIE_AR_END_BARRIER", "0")
    assert not ar._end_barrier_enabled()


def test_graph_and_eager_outputs_use_disjoint_pools() -> None:
    fake_runtime = SimpleNamespace(device=torch.device("cpu"), exchange_group=object())
    bundle = ar._RuntimeBundle(fake_runtime)

    graph_out = bundle.get_output((4, 4096), torch.bfloat16, allow_alloc=True)
    eager_out0 = bundle.get_eager_output((4, 4096), torch.bfloat16, allow_alloc=True)
    eager_out1 = bundle.get_eager_output((4, 4096), torch.bfloat16, allow_alloc=True)

    assert graph_out is not None
    assert eager_out0 is not None
    assert eager_out1 is not None
    assert graph_out.data_ptr() != eager_out0.data_ptr()
    assert eager_out0.data_ptr() != eager_out1.data_ptr()
    assert bundle.get_output((4, 4096), torch.bfloat16, allow_alloc=False) is graph_out


def test_graph_capture_wrapper_registers_only_after_clean_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class _Runtime:
        def register_graph_buffers(self) -> None:
            calls.append("register")

    fake_bundle = SimpleNamespace(
        warmup=lambda *args, **kwargs: None,
        warmup_eager=lambda *args, **kwargs: None,
        warmup_mhc_post=lambda *args, **kwargs: None,
        runtime=_Runtime(),
    )

    monkeypatch.setattr(ar, "_get_or_create_runtime", lambda *args, **kwargs: fake_bundle)

    @contextmanager
    def original_graph_capture(_self, *args, **kwargs):
        calls.append("enter_original")
        yield "ctx"
        calls.append("exit_original")

    wrapper = ar._make_graph_capture_wrapper(original_graph_capture)
    fake_group = object()
    fake_self = SimpleNamespace(cpu_group=fake_group, device=torch.device("cuda", 0))

    with wrapper(fake_self) as ctx:
        assert ctx == "ctx"
        calls.append("body")

    assert calls == ["enter_original", "body", "exit_original", "register"]


def test_graph_capture_wrapper_skips_registration_when_capture_unwinds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class _Runtime:
        def register_graph_buffers(self) -> None:
            calls.append("register")

    fake_bundle = SimpleNamespace(
        warmup=lambda *args, **kwargs: None,
        warmup_eager=lambda *args, **kwargs: None,
        warmup_mhc_post=lambda *args, **kwargs: None,
        runtime=_Runtime(),
    )

    monkeypatch.setattr(ar, "_get_or_create_runtime", lambda *args, **kwargs: fake_bundle)

    @contextmanager
    def original_graph_capture(_self, *args, **kwargs):
        calls.append("enter_original")
        yield "ctx"
        calls.append("exit_original")

    wrapper = ar._make_graph_capture_wrapper(original_graph_capture)
    fake_self = SimpleNamespace(cpu_group=object(), device=torch.device("cuda", 0))

    with pytest.raises(RuntimeError, match="capture failed"):
        with wrapper(fake_self):
            calls.append("body")
            raise RuntimeError("capture failed")

    assert calls == ["enter_original", "body"]
