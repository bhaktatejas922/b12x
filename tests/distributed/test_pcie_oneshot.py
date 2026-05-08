from __future__ import annotations

import json
import ctypes

import pytest
import torch

from b12x.distributed._cuda_ipc import CudaRTLibrary, cudaIpcMemHandle_t
from b12x.distributed.pcie_oneshot import (
    PCIeOneshotAllReduce,
    _compute_crossover_size,
    parse_pcie_oneshot_max_size,
)


class _FakeExt:
    def __init__(self):
        self.init_calls = []
        self.register_pcie_buffers_calls = []
        self.register_buffer_calls = []
        self.all_reduce_calls = []
        self.all_reduce_rsag_calls = []
        self.all_reduce_rsag_buffered_calls = []
        self.dispose_calls = []
        self.register_graph_buffers_calls = []
        self.handle_bytes = [1, 2, 3]
        self.offsets = [0, 64]

    def init_custom_ar(self, signal_ptrs, rank_data, rank):
        self.init_calls.append((tuple(signal_ptrs), rank_data.device.type, rank))
        return 12345

    def register_pcie_buffers(self, ptr, ptrs0, ptrs1):
        self.register_pcie_buffers_calls.append((ptr, tuple(ptrs0), tuple(ptrs1)))

    def register_buffer(self, ptr, peer_input_ptrs):
        self.register_buffer_calls.append((ptr, tuple(peer_input_ptrs)))

    def all_reduce(
        self,
        ptr,
        inp,
        out,
        reg_buffer=0,
        reg_buffer_bytes=0,
        threads=512,
        block_limit=36,
        use_registered_input=False,
    ):
        self.all_reduce_calls.append(
            (
                ptr,
                int(inp.data_ptr()),
                int(out.data_ptr()),
                reg_buffer,
                reg_buffer_bytes,
                threads,
                block_limit,
                use_registered_input,
            )
        )
        out.copy_(inp)

    def all_reduce_rsag(
        self,
        ptr,
        inp,
        out,
        threads=512,
        block_limit=36,
    ):
        self.all_reduce_rsag_calls.append(
            (
                ptr,
                int(inp.data_ptr()),
                int(out.data_ptr()),
                threads,
                block_limit,
            )
        )
        out.copy_(inp)

    def all_reduce_rsag_buffered(
        self,
        ptr,
        inp,
        out,
        threads=512,
        block_limit=36,
    ):
        self.all_reduce_rsag_buffered_calls.append(
            (
                ptr,
                int(inp.data_ptr()),
                int(out.data_ptr()),
                threads,
                block_limit,
            )
        )
        out.copy_(inp)

    def dispose(self, ptr):
        self.dispose_calls.append(ptr)

    def meta_size(self):
        return 256

    def get_graph_buffer_ipc_meta(self, ptr):
        return list(self.handle_bytes), list(self.offsets)

    def register_graph_buffers(self, ptr, handles, offsets):
        self.register_graph_buffers_calls.append((ptr, handles, offsets))

    def get_tensor_ipc_meta(self, inp):
        return list(self.handle_bytes), 0


class _FakeIpc:
    def __init__(self):
        self.opened = []
        self.closed = []

    def cudaIpcOpenMemHandleBytes(self, handle):
        self.opened.append(bytes(handle))
        return 1000 + len(self.opened) * 100

    def cudaIpcCloseMemHandle(self, ptr):
        self.closed.append(ptr)


def _make_runtime(
    *,
    rank=0,
    world_size=2,
    exchange_group=None,
    max_size=8 * 1024 * 1024,
    ipc=None,
    eager=False,
):
    return PCIeOneshotAllReduce(
        rank=rank,
        world_size=world_size,
        device=torch.device("cpu"),
        signal_ptrs=tuple(range(100, 100 + world_size)),
        eager_buffer_ptrs0=tuple(range(200, 200 + world_size)) if eager else None,
        eager_buffer_ptrs1=tuple(range(300, 300 + world_size)) if eager else None,
        exchange_group=exchange_group,
        ipc=ipc,
        max_size=max_size,
        ext_module=_FakeExt(),
    )


def test_parse_pcie_oneshot_max_size_accepts_auto_and_suffixes():
    assert parse_pcie_oneshot_max_size(None) is None
    assert parse_pcie_oneshot_max_size("auto") is None
    assert parse_pcie_oneshot_max_size("64KB") == 64 * 1024
    assert parse_pcie_oneshot_max_size("2m") == 2 * 1024 * 1024
    assert parse_pcie_oneshot_max_size(4096) == 4096


def test_compute_crossover_size_runs_fine_sweep():
    seen_sizes = []

    def benchmark(size_bytes: int) -> tuple[float, float]:
        seen_sizes.append(size_bytes)
        if size_bytes <= 48 * 1024:
            return 1.0, 2.0
        return 3.0, 2.0

    crossover, results = _compute_crossover_size(
        benchmark,
        ceiling_bytes=64 * 1024,
        fine_step_bytes=8 * 1024,
    )

    assert crossover == 48 * 1024
    assert 40 * 1024 in seen_sizes
    assert 48 * 1024 in seen_sizes
    assert 56 * 1024 in seen_sizes
    assert results[-1].size_bytes == 64 * 1024


def test_register_buffer_is_idempotent_for_same_mapping():
    runtime = _make_runtime()
    ext = runtime._ext

    runtime.register_buffer((111, 222))
    runtime.register_buffer((111, 222))

    assert ext.register_buffer_calls == [(12345, (111, 222))]


def test_register_buffer_rejects_mismatched_mapping_for_same_local_ptr():
    runtime = _make_runtime()

    runtime.register_buffer((111, 222))

    with pytest.raises(ValueError, match="already registered"):
        runtime.register_buffer((111, 333))


def test_all_reduce_registers_explicit_peer_ptrs_once():
    runtime = _make_runtime()
    ext = runtime._ext
    inp = torch.arange(8, dtype=torch.bfloat16)

    out0 = runtime.all_reduce(inp, peer_input_ptrs=(inp.data_ptr(), 222))
    out1 = runtime.all_reduce(inp, peer_input_ptrs=(inp.data_ptr(), 222))

    assert torch.equal(out0, inp)
    assert torch.equal(out1, inp)
    assert ext.register_buffer_calls == [(12345, (inp.data_ptr(), 222))]
    assert len(ext.all_reduce_calls) == 2
    assert ext.all_reduce_calls[0][-1] is True


def test_all_reduce_requires_registration_without_eager_buffers():
    runtime = _make_runtime()
    inp = torch.arange(8, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="peer_input_ptrs are required"):
        runtime.all_reduce(inp)


def test_all_reduce_rsag_registers_input_and_output_peer_ptrs():
    runtime = _make_runtime()
    ext = runtime._ext
    inp = torch.arange(8, dtype=torch.bfloat16)
    out = torch.empty_like(inp)

    result = runtime.all_reduce_rsag(
        inp,
        out=out,
        peer_input_ptrs=(inp.data_ptr(), 222),
        peer_output_ptrs=(out.data_ptr(), 333),
    )

    assert result is out
    assert torch.equal(out, inp)
    assert ext.register_buffer_calls == [
        (12345, (inp.data_ptr(), 222)),
        (12345, (out.data_ptr(), 333)),
    ]
    assert ext.all_reduce_rsag_calls == [
        (12345, inp.data_ptr(), out.data_ptr(), 512, 36)
    ]


def test_all_reduce_rsag_rejects_inplace_alias():
    runtime = _make_runtime()
    inp = torch.arange(8, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="distinct input and output"):
        runtime.all_reduce_rsag(
            inp,
            out=inp,
            peer_input_ptrs=(inp.data_ptr(), 222),
            peer_output_ptrs=(inp.data_ptr(), 222),
        )


def test_all_reduce_rsag_buffered_uses_eager_buffers():
    runtime = _make_runtime(eager=True)
    ext = runtime._ext
    inp = torch.arange(8, dtype=torch.bfloat16)

    out = runtime.all_reduce_rsag_buffered(inp)

    assert torch.equal(out, inp)
    assert ext.all_reduce_rsag_buffered_calls == [
        (12345, inp.data_ptr(), out.data_ptr(), 512, 36)
    ]


def test_all_reduce_rsag_buffered_requires_eager_buffers():
    runtime = _make_runtime()
    inp = torch.arange(8, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires eager IPC buffers"):
        runtime.all_reduce_rsag_buffered(inp)


def test_all_reduce_uses_buffered_rsag_when_threshold_is_set(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    runtime = _make_runtime(eager=True)
    ext = runtime._ext
    inp = torch.arange(8, dtype=torch.bfloat16)

    out = runtime.all_reduce(inp)

    assert torch.equal(out, inp)
    assert ext.all_reduce_calls == []
    assert ext.all_reduce_rsag_buffered_calls == [
        (12345, inp.data_ptr(), out.data_ptr(), 512, 36)
    ]


def test_all_reduce_inplace_uses_buffered_rsag_when_enabled(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    monkeypatch.setenv("B12X_PCIE_INPLACE_RSAG", "1")
    runtime = _make_runtime(eager=True, max_size=64)
    ext = runtime._ext
    inp = torch.arange(8, dtype=torch.bfloat16)

    assert runtime.should_allreduce_inplace(inp)
    out = runtime.all_reduce_inplace(inp)

    assert out is inp
    assert ext.all_reduce_calls == []
    assert ext.all_reduce_rsag_buffered_calls == [
        (12345, inp.data_ptr(), inp.data_ptr(), 512, 36)
    ]


def test_all_reduce_inplace_is_opt_in(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    runtime = _make_runtime(eager=True, max_size=64)
    inp = torch.arange(8, dtype=torch.bfloat16)

    assert not runtime.should_allreduce_inplace(inp)
    with pytest.raises(ValueError, match="in-place RSAG requirements"):
        runtime.all_reduce_inplace(inp)


def test_all_reduce_inplace_can_use_registered_rsag(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    monkeypatch.setenv("B12X_PCIE_INPLACE_RSAG", "1")
    monkeypatch.setenv("B12X_PCIE_INPLACE_RSAG_REGISTERED", "1")
    runtime = _make_runtime(eager=True, exchange_group=object(), max_size=64)
    ext = runtime._ext
    inp = torch.arange(8, dtype=torch.bfloat16)

    runtime.register_tensor = lambda tensor: runtime.register_buffer((tensor.data_ptr(), 222))

    assert runtime.should_allreduce_inplace(inp)
    out = runtime.all_reduce_inplace(inp)

    assert out is inp
    assert ext.all_reduce_calls == []
    assert ext.all_reduce_rsag_calls == [
        (12345, inp.data_ptr(), inp.data_ptr(), 512, 36)
    ]
    assert ext.all_reduce_rsag_buffered_calls == []


def test_all_reduce_rejects_inputs_larger_than_small_eager_buffer():
    runtime = _make_runtime(eager=True, max_size=64)
    runtime.eager_buffer_bytes = 16
    inp = torch.arange(16, dtype=torch.bfloat16)

    assert not runtime.should_allreduce(inp)


def test_all_reduce_can_route_large_inputs_to_registered_rsag(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    monkeypatch.setenv("B12X_PCIE_RSAG_REGISTERED", "1")
    runtime = _make_runtime(eager=True, max_size=64)
    runtime.eager_buffer_bytes = 16
    ext = runtime._ext
    calls = []
    inp = torch.arange(16, dtype=torch.bfloat16)

    def fake_registered_rsag(tensor, *, out=None):
        calls.append((int(tensor.data_ptr()), int(out.data_ptr())))
        out.copy_(tensor)
        return out

    monkeypatch.setattr(runtime, "all_reduce_rsag", fake_registered_rsag)

    out = runtime.all_reduce(inp)

    assert torch.equal(out, inp)
    assert calls == [(int(inp.data_ptr()), int(out.data_ptr()))]
    assert ext.all_reduce_calls == []
    assert ext.all_reduce_rsag_buffered_calls == []


def test_all_reduce_can_route_large_graph_inputs_to_rsag(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    monkeypatch.setenv("B12X_PCIE_RSAG_REGISTERED", "1")
    monkeypatch.setenv("B12X_PCIE_RSAG_GRAPH", "1")
    monkeypatch.setattr(
        "b12x.distributed.pcie_oneshot._is_current_stream_capturing",
        lambda device: True,
    )
    runtime = _make_runtime(eager=True, max_size=64)
    runtime.eager_buffer_bytes = 16
    ext = runtime._ext
    inp = torch.arange(128, dtype=torch.bfloat16)

    assert runtime.should_allreduce(inp)
    out = runtime.all_reduce(inp)

    assert torch.equal(out, inp)
    assert ext.register_buffer_calls == []
    assert ext.all_reduce_calls == []
    assert ext.all_reduce_rsag_calls == [
        (12345, inp.data_ptr(), out.data_ptr(), 512, 36)
    ]
    assert ext.all_reduce_rsag_buffered_calls == []


def test_graph_rsag_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    monkeypatch.setenv("B12X_PCIE_RSAG_REGISTERED", "1")
    monkeypatch.setattr(
        "b12x.distributed.pcie_oneshot._is_current_stream_capturing",
        lambda device: True,
    )
    runtime = _make_runtime(eager=True, max_size=64)
    runtime.eager_buffer_bytes = 16
    inp = torch.arange(128, dtype=torch.bfloat16)

    assert not runtime.should_allreduce(inp)
    with pytest.raises(ValueError, match="B12X_PCIE_RSAG_GRAPH"):
        runtime.all_reduce_rsag(inp)


def test_graph_only_rsag_allows_capture_warmup_predicate(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    monkeypatch.setenv("B12X_PCIE_RSAG_REGISTERED", "1")
    monkeypatch.setenv("B12X_PCIE_RSAG_GRAPH", "1")
    monkeypatch.setenv("B12X_PCIE_RSAG_GRAPH_ONLY", "1")
    runtime = _make_runtime(eager=True, max_size=64)
    runtime.eager_buffer_bytes = 16
    inp = torch.arange(128, dtype=torch.bfloat16)

    assert not runtime.should_allreduce(inp)
    assert runtime.should_allreduce(inp, graph_warmup=True)


def test_graph_only_oneshot_allows_capture_warmup_predicate(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_ONESHOT_GRAPH_ONLY", "1")
    runtime = _make_runtime(eager=True, max_size=64)
    inp = torch.arange(8, dtype=torch.bfloat16)

    assert not runtime.should_allreduce(inp)
    assert runtime.should_allreduce(inp, graph_warmup=True)


def test_graph_only_oneshot_allows_actual_capture(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_ONESHOT_GRAPH_ONLY", "1")
    monkeypatch.setattr(
        "b12x.distributed.pcie_oneshot._is_current_stream_capturing",
        lambda device: True,
    )
    runtime = _make_runtime(eager=True, max_size=64)
    inp = torch.arange(8, dtype=torch.bfloat16)

    assert runtime.should_allreduce(inp)


def test_all_reduce_registered_rsag_bypasses_oneshot_max_size(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    monkeypatch.setenv("B12X_PCIE_RSAG_REGISTERED", "1")
    runtime = _make_runtime(eager=True, max_size=64)
    runtime.eager_buffer_bytes = 16
    ext = runtime._ext
    calls = []
    inp = torch.arange(128, dtype=torch.bfloat16)

    def fake_registered_rsag(tensor, *, out=None):
        calls.append((int(tensor.data_ptr()), int(out.data_ptr())))
        out.copy_(tensor)
        return out

    monkeypatch.setattr(runtime, "all_reduce_rsag", fake_registered_rsag)

    assert runtime.should_allreduce(inp)
    out = runtime.all_reduce(inp)

    assert torch.equal(out, inp)
    assert calls == [(int(inp.data_ptr()), int(out.data_ptr()))]
    assert ext.all_reduce_calls == []
    assert ext.all_reduce_rsag_buffered_calls == []


def test_all_reduce_inplace_registered_rsag_bypasses_oneshot_max_size(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    monkeypatch.setenv("B12X_PCIE_INPLACE_RSAG", "1")
    monkeypatch.setenv("B12X_PCIE_INPLACE_RSAG_REGISTERED", "1")
    runtime = _make_runtime(eager=True, exchange_group=object(), max_size=64)
    runtime.eager_buffer_bytes = 16
    ext = runtime._ext
    inp = torch.arange(128, dtype=torch.bfloat16)

    runtime.register_tensor = lambda tensor: runtime.register_buffer((tensor.data_ptr(), 222))

    assert runtime.should_allreduce_inplace(inp)
    out = runtime.all_reduce_inplace(inp)

    assert out is inp
    assert ext.all_reduce_calls == []
    assert ext.all_reduce_rsag_calls == [
        (12345, inp.data_ptr(), inp.data_ptr(), 512, 36)
    ]
    assert ext.all_reduce_rsag_buffered_calls == []


def test_all_reduce_inplace_registered_rsag_respects_explicit_max(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_RSAG_MIN_SIZE", "16")
    monkeypatch.setenv("B12X_PCIE_INPLACE_RSAG", "1")
    monkeypatch.setenv("B12X_PCIE_INPLACE_RSAG_REGISTERED", "1")
    monkeypatch.setenv("B12X_PCIE_INPLACE_RSAG_MAX_SIZE", "128")
    runtime = _make_runtime(eager=True, exchange_group=object(), max_size=64)
    inp = torch.arange(128, dtype=torch.bfloat16)

    assert not runtime.should_allreduce_inplace(inp)
    with pytest.raises(ValueError, match="in-place RSAG requirements"):
        runtime.all_reduce_inplace(inp)


def test_should_allreduce_checks_device_dtype_size_alignment_and_contiguity():
    runtime = _make_runtime(max_size=16)

    good = torch.arange(8, dtype=torch.bfloat16)
    assert runtime.should_allreduce(good) is True
    assert runtime.should_allreduce(torch.arange(4, dtype=torch.int32)) is False
    assert runtime.should_allreduce(torch.arange(16, dtype=torch.bfloat16)) is False
    assert runtime.should_allreduce(torch.arange(7, dtype=torch.bfloat16)) is False
    assert runtime.should_allreduce(torch.arange(16, dtype=torch.bfloat16)[::2]) is False


def test_graph_buffer_api_exposes_explicit_registration_hooks():
    runtime = _make_runtime()
    ext = runtime._ext

    assert runtime.get_graph_buffer_ipc_meta() == ([1, 2, 3], [0, 64])

    runtime.register_graph_buffers_from_ranks(
        ([1, 2, 3], [4, 5, 6]),
        ([0, 64], [8, 72]),
    )

    assert ext.register_graph_buffers_calls == [
        (12345, [[1, 2, 3], [4, 5, 6]], [[0, 64], [8, 72]])
    ]


def test_register_tensor_exchanges_ipc_handles(monkeypatch):
    remote_meta = {
        0: ([1, 2, 3], 0),
        1: ([9, 8, 7], 64),
    }

    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_process_group_ranks", lambda group=None: [0, 1])

    def fake_broadcast(object_list, src, group=None, device=None):
        object_list[0] = remote_meta[src]

    monkeypatch.setattr("torch.distributed.broadcast_object_list", fake_broadcast)

    ipc = _FakeIpc()
    runtime = _make_runtime(exchange_group=object(), ipc=ipc)
    ext = runtime._ext
    inp = torch.arange(8, dtype=torch.bfloat16)

    peer_ptrs = runtime.register_tensor(inp)

    assert peer_ptrs == (inp.data_ptr(), 1164)
    assert ext.register_buffer_calls == [(12345, peer_ptrs)]
    runtime.close()
    assert ipc.closed == [1100]


def test_register_graph_buffers_uses_exchange_group_broadcast(monkeypatch):
    remote_meta = {
        0: ([1, 2, 3], [0, 64]),
        1: ([9, 8, 7], [16, 80]),
    }

    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_process_group_ranks", lambda group=None: [0, 1])

    def fake_broadcast(object_list, src, group=None, device=None):
        object_list[0] = remote_meta[src]

    monkeypatch.setattr("torch.distributed.broadcast_object_list", fake_broadcast)

    runtime = _make_runtime(exchange_group=object())
    ext = runtime._ext
    runtime.register_graph_buffers()

    assert ext.register_graph_buffers_calls == [
        (12345, [[1, 2, 3], [9, 8, 7]], [[0, 64], [16, 80]])
    ]


def test_object_exchange_uses_cuda_device_for_nccl(monkeypatch):
    remote_meta = {
        0: ([1, 2, 3], [0, 64]),
        1: ([9, 8, 7], [16, 80]),
    }
    seen_devices = []

    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_process_group_ranks", lambda group=None: [0, 1])
    monkeypatch.setattr("torch.distributed.get_backend", lambda group=None: "nccl")
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.current_device", lambda: 3)

    def fake_broadcast(object_list, src, group=None, device=None):
        seen_devices.append(device)
        object_list[0] = remote_meta[src]

    monkeypatch.setattr("torch.distributed.broadcast_object_list", fake_broadcast)

    runtime = _make_runtime(exchange_group=object())
    runtime.register_graph_buffers()

    assert {str(device) for device in seen_devices} == {"cuda:3"}


def test_cuda_ipc_open_accepts_short_driver_handle():
    runtime = CudaRTLibrary.__new__(CudaRTLibrary)
    seen = {}

    def fake_open(ptr_ref, handle, flags):
        seen["handle"] = bytes(handle)
        seen["flags"] = flags
        ptr_ref._obj.value = 1234
        return 0

    runtime.funcs = {
        "cudaIpcOpenMemHandle": fake_open,
        "cudaGetErrorString": lambda code: b"ok",
    }

    ptr = CudaRTLibrary.cudaIpcOpenMemHandleBytes(runtime, bytes([7]) * 64)

    assert ptr == 1234
    assert len(seen["handle"]) == ctypes.sizeof(cudaIpcMemHandle_t)
    assert seen["handle"][:64] == bytes([7]) * 64
    assert seen["handle"][64:] == bytes(ctypes.sizeof(cudaIpcMemHandle_t) - 64)


def test_capture_registers_graph_buffers_after_context(monkeypatch):
    runtime = _make_runtime(exchange_group=object())
    calls = []

    monkeypatch.setattr(runtime, "register_graph_buffers", lambda: calls.append("registered"))

    with runtime.capture():
        pass

    assert calls == ["registered"]


def test_env_knobs_are_forwarded_to_extension(monkeypatch):
    monkeypatch.setenv("B12X_PCIE_ONESHOT_THREADS", "256")
    monkeypatch.setenv("B12X_PCIE_ONESHOT_BLOCK_LIMIT", "12")
    runtime = _make_runtime()
    ext = runtime._ext
    inp = torch.arange(8, dtype=torch.bfloat16)

    runtime.all_reduce(inp, peer_input_ptrs=(inp.data_ptr(), 222))

    assert ext.all_reduce_calls[-1][-3:] == (256, 12, True)


def test_stats_are_emitted_when_enabled(monkeypatch, tmp_path):
    monkeypatch.setenv("B12X_PCIE_AR_STATS_DIR", str(tmp_path))
    runtime = _make_runtime(max_size=16)
    inp = torch.arange(8, dtype=torch.bfloat16)
    too_large = torch.arange(16, dtype=torch.bfloat16)

    assert runtime.should_allreduce(inp) is True
    assert runtime.should_allreduce(too_large) is False
    runtime.all_reduce(inp, peer_input_ptrs=(inp.data_ptr(), 222))
    runtime.close()

    [stats_file] = tmp_path.glob("pcie_ar_rank0_pid*.json")
    payload = json.loads(stats_file.read_text())
    checks = {(item["reason"], item["bytes"]): item["count"] for item in payload["checks"]}
    calls = {(item["mode"], item["bytes"]): item["count"] for item in payload["calls"]}
    assert checks[("ok", 16)] >= 1
    assert checks[("size", 32)] == 1
    assert calls[("explicit_registered", 16)] == 1


def test_stats_include_rsag_calls_when_enabled(monkeypatch, tmp_path):
    monkeypatch.setenv("B12X_PCIE_AR_STATS_DIR", str(tmp_path))
    runtime = _make_runtime(max_size=16)
    inp = torch.arange(8, dtype=torch.bfloat16)
    out = torch.empty_like(inp)

    runtime.all_reduce_rsag(
        inp,
        out=out,
        peer_input_ptrs=(inp.data_ptr(), 222),
        peer_output_ptrs=(out.data_ptr(), 333),
    )
    runtime.close()

    [stats_file] = tmp_path.glob("pcie_ar_rank0_pid*.json")
    payload = json.loads(stats_file.read_text())
    calls = {(item["mode"], item["bytes"]): item["count"] for item in payload["calls"]}
    assert calls[("rsag_registered", 16)] == 1
