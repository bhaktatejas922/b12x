"""PCIe oneshot allreduce runtime with optional crossover autotuning."""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup
from torch.utils.cpp_extension import load

from ._cuda_ipc import CudaRTLibrary


logger = logging.getLogger(__name__)

SUPPORTED_WORLD_SIZES = (2, 4, 6, 8)
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
DEFAULT_MAX_SIZE = 8 * 1024 * 1024
DEFAULT_RANK_DATA_BYTES = 8 * 1024 * 1024
AUTOTUNE_CEILING = 1 * 1024 * 1024
AUTOTUNE_FINE_STEP = 8 * 1024
DEFAULT_THREADS = 512
DEFAULT_BLOCK_LIMIT = 36
MAX_BLOCK_LIMIT = DEFAULT_BLOCK_LIMIT


def parse_pcie_oneshot_max_size(value: str | int | None) -> Optional[int]:
    """Parse a byte-size string, or return ``None`` for ``auto``."""

    if value is None:
        return None
    if isinstance(value, int):
        return value
    if value.lower() == "auto":
        return None
    normalized = value.upper().strip()
    suffixes = {
        "KB": 1024,
        "K": 1024,
        "MB": 1024 * 1024,
        "M": 1024 * 1024,
    }
    for suffix, multiplier in sorted(suffixes.items(), key=lambda item: -len(item[0])):
        if normalized.endswith(suffix):
            return int(normalized[: -len(suffix)]) * multiplier
    return int(value)


def _env_size(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    parsed = parse_pcie_oneshot_max_size(value)
    if parsed is None:
        return default
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return parsed


def _env_optional_size(name: str) -> Optional[int]:
    value = os.getenv(name)
    if value is None or value == "":
        return None
    parsed = parse_pcie_oneshot_max_size(value)
    if parsed is None:
        return None
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return parsed


def _env_int(name: str, default: int, *, min_value: int = 1, max_value: Optional[int] = None) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    parsed = int(value)
    if parsed < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return parsed


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _normalize_device(device: torch.device | int | str) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        return torch.device(f"cuda:{device}")
    return torch.device(device)


def _is_weak_contiguous(inp: torch.Tensor) -> bool:
    if inp.is_contiguous():
        return True
    storage = inp.untyped_storage()
    return storage.nbytes() - inp.storage_offset() * inp.element_size() == inp.numel() * inp.element_size()


def _resolve_exchange_group(
    exchange_group: Optional[ProcessGroup],
    process_group: Optional[ProcessGroup],
) -> Optional[ProcessGroup]:
    if exchange_group is not None and process_group is not None and exchange_group is not process_group:
        raise ValueError("pass only one of exchange_group or process_group")
    return exchange_group if exchange_group is not None else process_group


def _group_ranks(group: ProcessGroup) -> list[int]:
    world_size = dist.get_world_size(group=group)
    if hasattr(dist, "get_process_group_ranks"):
        ranks = sorted(dist.get_process_group_ranks(group=group))
        if len(ranks) != world_size:
            raise RuntimeError("process-group rank list does not match world size")
        return ranks
    return list(range(world_size))


def _torch_is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if is_compiling is not None:
        try:
            if bool(is_compiling()):
                return True
        except Exception:
            pass
    dynamo = getattr(torch, "_dynamo", None)
    is_compiling = getattr(dynamo, "is_compiling", None)
    if is_compiling is not None:
        try:
            return bool(is_compiling())
        except Exception:
            return False
    return False


def _object_collective_device(group: ProcessGroup) -> torch.device:
    try:
        backend = str(dist.get_backend(group)).lower()
    except Exception:
        return torch.device("cpu")
    if "nccl" in backend and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _is_current_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    # `torch.cuda.is_current_stream_capturing()` returns a Python bool from a
    # torch API. Dynamo cannot place that in an FX output while compiling
    # SGLang piecewise CUDA graphs, so treat compile-time probes as eager
    # warmup probes. Real CUDA graph capture still runs this branch outside
    # Dynamo.
    if _torch_is_compiling():
        return False
    return torch.cuda.is_current_stream_capturing()


def _broadcast_gather_object(local_object: object, group: ProcessGroup) -> list[object]:
    # `broadcast_object_list` is more robust than `all_gather_object` for
    # the CPU-side exchange that happens around IPC setup and graph capture.
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)
    all_objects: list[list[object | None]] = [[None] for _ in range(world_size)]
    all_objects[rank][0] = local_object
    device = _object_collective_device(group)
    for index, src_rank in enumerate(_group_ranks(group)):
        dist.broadcast_object_list(all_objects[index], src=src_rank, group=group, device=device)
    return [entry[0] for entry in all_objects]


@dataclass(frozen=True)
class _OwnedSharedBuffer:
    local_ptr: int
    peer_ptrs: tuple[int, ...]
    remote_ptrs: tuple[int, ...]


@dataclass(frozen=True)
class _BenchmarkResult:
    size_bytes: int
    custom_us: float
    nccl_us: float
    winner: str


class _PcieAllReduceStats:
    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        max_size: int,
        threads: int,
        block_limit: int,
    ):
        self.rank = rank
        self.world_size = world_size
        self.device = str(device)
        self.max_size = int(max_size)
        self.threads = int(threads)
        self.block_limit = int(block_limit)
        self._stats_dir = os.getenv("B12X_PCIE_AR_STATS_DIR")
        self._flush_every = int(os.getenv("B12X_PCIE_AR_STATS_FLUSH_EVERY", "0") or "0")
        self._checks: Counter[tuple[str, str, str, int, str]] = Counter()
        self._calls: Counter[tuple[str, str, int, str]] = Counter()
        self._registrations: Counter[tuple[str, str, int, str]] = Counter()
        self._registration_ms: Counter[tuple[str, str, int, str]] = Counter()
        self._flush_count = 0
        self._record_count = 0

    @property
    def enabled(self) -> bool:
        return bool(self._stats_dir)

    @staticmethod
    def _shape(inp: torch.Tensor) -> str:
        return "x".join(str(int(dim)) for dim in inp.shape) or "scalar"

    @staticmethod
    def _dtype(inp: torch.Tensor) -> str:
        return str(inp.dtype).replace("torch.", "")

    @staticmethod
    def _bytes(inp: torch.Tensor) -> int:
        return int(inp.numel() * inp.element_size())

    def record_check(self, inp: torch.Tensor, *, reason: str) -> None:
        if not self.enabled or _torch_is_compiling():
            return
        self._checks[(reason, self._dtype(inp), self._shape(inp), self._bytes(inp), str(inp.device))] += 1

    def record_call(self, inp: torch.Tensor, *, mode: str) -> None:
        if not self.enabled or _torch_is_compiling():
            return
        self._calls[(mode, self._dtype(inp), self._bytes(inp), self._shape(inp))] += 1
        self._record_count += 1
        if self._flush_every > 0 and self._record_count % self._flush_every == 0:
            self.flush()

    def record_registration(self, inp: torch.Tensor, *, mode: str, elapsed_s: float = 0.0) -> None:
        if not self.enabled or _torch_is_compiling():
            return
        key = (mode, self._dtype(inp), self._bytes(inp), self._shape(inp))
        self._registrations[key] += 1
        self._registration_ms[key] += float(elapsed_s) * 1000.0
        self._record_count += 1
        if self._flush_every > 0 and self._record_count % self._flush_every == 0:
            self.flush()

    def flush(self) -> None:
        if not self.enabled:
            return
        stats_dir = Path(self._stats_dir).expanduser()
        stats_dir.mkdir(parents=True, exist_ok=True)
        self._flush_count += 1
        stem = f"pcie_ar_rank{self.rank}_pid{os.getpid()}"
        payload = {
            "rank": self.rank,
            "world_size": self.world_size,
            "device": self.device,
            "max_size": self.max_size,
            "rsag_max_size": getattr(self, "rsag_max_size", None),
            "inplace_rsag_max_size": getattr(self, "inplace_rsag_max_size", None),
            "threads": self.threads,
            "block_limit": self.block_limit,
            "oneshot_route_max_size": getattr(self, "oneshot_route_max_size", self.max_size),
            "flush_count": self._flush_count,
            "checks": [
                {
                    "reason": reason,
                    "dtype": dtype,
                    "shape": shape,
                    "bytes": size_bytes,
                    "device": device,
                    "count": count,
                }
                for (reason, dtype, shape, size_bytes, device), count in sorted(self._checks.items())
            ],
            "calls": [
                {
                    "mode": mode,
                    "dtype": dtype,
                    "bytes": size_bytes,
                    "shape": shape,
                    "count": count,
                }
                for (mode, dtype, size_bytes, shape), count in sorted(self._calls.items())
            ],
            "registrations": [
                {
                    "mode": mode,
                    "dtype": dtype,
                    "bytes": size_bytes,
                    "shape": shape,
                    "count": count,
                    "total_ms": self._registration_ms[(mode, dtype, size_bytes, shape)],
                }
                for (mode, dtype, size_bytes, shape), count in sorted(self._registrations.items())
            ],
        }

        import json

        (stats_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        with (stats_dir / f"{stem}.tsv").open("w") as f:
            f.write("kind\treason_or_mode\tdtype\tbytes\tshape\tdevice\tcount\n")
            for item in payload["checks"]:
                f.write(
                    "check\t{reason}\t{dtype}\t{bytes}\t{shape}\t{device}\t{count}\n".format(**item)
                )
            for item in payload["calls"]:
                f.write(
                    "call\t{mode}\t{dtype}\t{bytes}\t{shape}\t\t{count}\n".format(**item)
                )
            for item in payload["registrations"]:
                f.write(
                    "registration\t{mode}\t{dtype}\t{bytes}\t{shape}\t{total_ms:.6f}\t{count}\n".format(**item)
                )


@lru_cache(maxsize=1)
def _load_extension():
    source = Path(__file__).with_name("pcie_oneshot.cu")
    verbose = os.getenv("B12X_PCIE_ONESHOT_VERBOSE_BUILD", "0") == "1"
    ext_name = os.getenv("B12X_PCIE_ONESHOT_EXT_NAME", "b12x_pcie_oneshot_ext_v3")
    return load(
        name=ext_name,
        sources=[str(source)],
        extra_cuda_cflags=["-O2", "--expt-relaxed-constexpr"],
        extra_ldflags=["-lcuda"],
        verbose=verbose,
    )


def _compute_crossover_size(
    benchmark: Callable[[int], tuple[float, float]],
    *,
    ceiling_bytes: int = AUTOTUNE_CEILING,
    fine_step_bytes: int = AUTOTUNE_FINE_STEP,
) -> tuple[int, list[_BenchmarkResult]]:
    coarse_sizes = []
    current = 1024
    while current <= ceiling_bytes:
        coarse_sizes.append(current)
        current *= 2

    results: list[_BenchmarkResult] = []
    seen_sizes: set[int] = set()
    first_nccl_win: Optional[int] = None
    last_custom_win = 0

    def record(size_bytes: int) -> None:
        nonlocal first_nccl_win, last_custom_win
        custom_us, nccl_us = benchmark(size_bytes)
        winner = "custom" if custom_us < nccl_us else "NCCL"
        results.append(_BenchmarkResult(size_bytes, custom_us, nccl_us, winner))
        seen_sizes.add(size_bytes)
        if winner == "custom":
            last_custom_win = max(last_custom_win, size_bytes)
        elif first_nccl_win is None:
            first_nccl_win = size_bytes

    for size_bytes in coarse_sizes:
        record(size_bytes)

    if last_custom_win > 0 and first_nccl_win is not None:
        fine_start = last_custom_win
        fine_end = min(first_nccl_win, last_custom_win * 4)
        fine_size = fine_start + fine_step_bytes
        while fine_size < fine_end:
            aligned = (fine_size // 16) * 16
            if aligned not in seen_sizes:
                record(aligned)
            fine_size += fine_step_bytes

    results.sort(key=lambda item: item.size_bytes)
    crossover = 1024
    for result in results:
        if result.winner == "custom":
            crossover = result.size_bytes
    return crossover, results


class PCIeOneshotAllReduce:
    """Standalone unfused PCIe oneshot allreduce runtime."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        signal_ptrs: Sequence[int],
        eager_buffer_ptrs0: Optional[Sequence[int]] = None,
        eager_buffer_ptrs1: Optional[Sequence[int]] = None,
        exchange_group: Optional[ProcessGroup] = None,
        process_group: Optional[ProcessGroup] = None,
        ipc: Optional[CudaRTLibrary] = None,
        owned_buffers: Optional[Sequence[_OwnedSharedBuffer]] = None,
        max_size: int = DEFAULT_MAX_SIZE,
        eager_buffer_bytes: Optional[int] = None,
        rank_data_bytes: int = DEFAULT_RANK_DATA_BYTES,
        ext_module=None,
    ):
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(f"unsupported world size {world_size}")
        if rank < 0 or rank >= world_size:
            raise ValueError(f"invalid rank {rank} for world size {world_size}")
        if len(signal_ptrs) != world_size:
            raise ValueError("signal_ptrs must match world size")
        if (eager_buffer_ptrs0 is None) != (eager_buffer_ptrs1 is None):
            raise ValueError("eager buffers must be provided as a pair")
        if eager_buffer_ptrs0 is not None and len(eager_buffer_ptrs0) != world_size:
            raise ValueError("eager_buffer_ptrs0 must match world size")
        if eager_buffer_ptrs1 is not None and len(eager_buffer_ptrs1) != world_size:
            raise ValueError("eager_buffer_ptrs1 must match world size")

        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = _normalize_device(device)
        self.exchange_group = _resolve_exchange_group(exchange_group, process_group)
        # Compatibility alias for older callers that still refer to this as
        # `process_group`.
        self.process_group = self.exchange_group
        self.max_size = int(max_size)
        self.eager_buffer_bytes = int(eager_buffer_bytes if eager_buffer_bytes is not None else max_size)
        self.threads = _env_int("B12X_PCIE_ONESHOT_THREADS", DEFAULT_THREADS, min_value=1, max_value=512)
        self.block_limit = _env_int(
            "B12X_PCIE_ONESHOT_BLOCK_LIMIT",
            DEFAULT_BLOCK_LIMIT,
            min_value=1,
            max_value=MAX_BLOCK_LIMIT,
        )
        self.rsag_min_size = _env_optional_size("B12X_PCIE_RSAG_MIN_SIZE")
        self.rsag_max_size = _env_optional_size("B12X_PCIE_RSAG_MAX_SIZE")
        self.rsag_registered_enabled = os.getenv("B12X_PCIE_RSAG_REGISTERED", "0") == "1"
        self.rsag_graph_enabled = _env_bool("B12X_PCIE_RSAG_GRAPH", False)
        self.rsag_graph_only = _env_bool("B12X_PCIE_RSAG_GRAPH_ONLY", False)
        self.oneshot_graph_only = _env_bool("B12X_PCIE_ONESHOT_GRAPH_ONLY", False)
        self.grid_barrier_enabled = _env_bool("B12X_PCIE_GRID_BARRIER", False)
        self.inplace_rsag_enabled = os.getenv("B12X_PCIE_INPLACE_RSAG", "0") == "1"
        self.inplace_rsag_registered_enabled = os.getenv("B12X_PCIE_INPLACE_RSAG_REGISTERED", "0") == "1"
        self.inplace_rsag_min_size = (
            _env_optional_size("B12X_PCIE_INPLACE_RSAG_MIN_SIZE")
            or self.rsag_min_size
        )
        self.inplace_rsag_max_size = (
            _env_optional_size("B12X_PCIE_INPLACE_RSAG_MAX_SIZE")
            or self.rsag_max_size
        )
        self.oneshot_route_max_size = self.max_size
        if self.rsag_min_size is not None:
            self.oneshot_route_max_size = min(
                self.max_size,
                max(0, self.rsag_min_size - 1),
                _env_size("B12X_PCIE_ONESHOT_ROUTE_MAX_SIZE", DEFAULT_MAX_SIZE),
            )
        self._ipc = ipc
        if self._ipc is None and (ext_module is None or owned_buffers):
            self._ipc = CudaRTLibrary()
        self._signal_ptrs = tuple(int(ptr) for ptr in signal_ptrs)
        self._owned_buffers = list(owned_buffers or [])
        self._registered_input_ptrs: dict[int, tuple[int, ...]] = {}
        self._registered_remote_input_bases: dict[int, tuple[int, ...]] = {}
        self._registered_peer_bases_by_handle: dict[bytes, tuple[int, ...]] = {}
        self._symmetric_offset_handles: set[bytes] = set()
        self._nonsymmetric_offset_handles: set[bytes] = set()
        self._opened_remote_bases: dict[bytes, int] = {}
        self._closed = False
        self._ext = ext_module or _load_extension()
        self._stats = _PcieAllReduceStats(
            rank=self.rank,
            world_size=self.world_size,
            device=self.device,
            max_size=self.max_size,
            threads=self.threads,
            block_limit=self.block_limit,
        )
        self._stats.oneshot_route_max_size = self.oneshot_route_max_size
        self._stats.rsag_max_size = self.rsag_max_size
        self._stats.inplace_rsag_max_size = self.inplace_rsag_max_size

        if ext_module is None and self.device.type != "cuda":
            raise ValueError("PCIe oneshot allreduce requires a CUDA device")

        self.rank_data = torch.empty(rank_data_bytes, dtype=torch.uint8, device=self.device)
        self._ptr = self._ext.init_custom_ar(list(self._signal_ptrs), self.rank_data, self.rank)

        self._eager_ptrs: Optional[tuple[tuple[int, ...], tuple[int, ...]]] = None
        if eager_buffer_ptrs0 is not None and eager_buffer_ptrs1 is not None:
            self._eager_ptrs = (
                tuple(int(ptr) for ptr in eager_buffer_ptrs0),
                tuple(int(ptr) for ptr in eager_buffer_ptrs1),
            )
            self._ext.register_pcie_buffers(
                self._ptr,
                list(self._eager_ptrs[0]),
                list(self._eager_ptrs[1]),
            )

    @classmethod
    def from_ipc(
        cls,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        signal_ptrs: Sequence[int],
        eager_buffer_ptrs0: Optional[Sequence[int]] = None,
        eager_buffer_ptrs1: Optional[Sequence[int]] = None,
        exchange_group: Optional[ProcessGroup] = None,
        process_group: Optional[ProcessGroup] = None,
        max_size: int = DEFAULT_MAX_SIZE,
        eager_buffer_bytes: Optional[int] = None,
        rank_data_bytes: int = DEFAULT_RANK_DATA_BYTES,
        ext_module=None,
    ) -> "PCIeOneshotAllReduce":
        return cls(
            rank=rank,
            world_size=world_size,
            device=device,
            signal_ptrs=signal_ptrs,
            eager_buffer_ptrs0=eager_buffer_ptrs0,
            eager_buffer_ptrs1=eager_buffer_ptrs1,
            exchange_group=exchange_group,
            process_group=process_group,
            max_size=max_size,
            eager_buffer_bytes=eager_buffer_bytes,
            rank_data_bytes=rank_data_bytes,
            ext_module=ext_module,
        )

    @classmethod
    def from_exchange_group(
        cls,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        eager_buffer_bytes: int = DEFAULT_MAX_SIZE,
        max_size: int = DEFAULT_MAX_SIZE,
        rank_data_bytes: int = DEFAULT_RANK_DATA_BYTES,
        ext_module=None,
    ) -> "PCIeOneshotAllReduce":
        rank = dist.get_rank(group=exchange_group)
        world_size = dist.get_world_size(group=exchange_group)
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(f"unsupported world size {world_size}")

        device_obj = _normalize_device(device)
        if device_obj.type != "cuda":
            raise ValueError("PCIe oneshot requires a CUDA device")

        ipc = CudaRTLibrary()
        ipc.cudaSetDevice(device_obj.index or 0)
        ext = ext_module or _load_extension()

        owned_buffers: list[_OwnedSharedBuffer] = []
        signal_buf = cls._allocate_shared_buffer(
            exchange_group,
            ext.meta_size(),
            zero_fill=True,
            ipc=ipc,
        )
        owned_buffers.append(signal_buf)
        eager0 = cls._allocate_shared_buffer(
            exchange_group,
            eager_buffer_bytes,
            zero_fill=False,
            ipc=ipc,
        )
        eager1 = cls._allocate_shared_buffer(
            exchange_group,
            eager_buffer_bytes,
            zero_fill=False,
            ipc=ipc,
        )
        owned_buffers.extend([eager0, eager1])

        return cls(
            rank=rank,
            world_size=world_size,
            device=device_obj,
            signal_ptrs=signal_buf.peer_ptrs,
            eager_buffer_ptrs0=eager0.peer_ptrs,
            eager_buffer_ptrs1=eager1.peer_ptrs,
            exchange_group=exchange_group,
            ipc=ipc,
            owned_buffers=owned_buffers,
            max_size=max_size,
            eager_buffer_bytes=eager_buffer_bytes,
            rank_data_bytes=rank_data_bytes,
            ext_module=ext,
        )

    @classmethod
    def from_process_group(
        cls,
        *,
        process_group: ProcessGroup,
        device: torch.device | int | str,
        max_input_bytes: int = DEFAULT_MAX_SIZE,
        eager_buffer_bytes: Optional[int] = None,
        max_size: int = DEFAULT_MAX_SIZE,
        rank_data_bytes: int = DEFAULT_RANK_DATA_BYTES,
        ext_module=None,
    ) -> "PCIeOneshotAllReduce":
        return cls.from_exchange_group(
            exchange_group=process_group,
            device=device,
            eager_buffer_bytes=max_input_bytes if eager_buffer_bytes is None else eager_buffer_bytes,
            max_size=max_size,
            rank_data_bytes=rank_data_bytes,
            ext_module=ext_module,
        )

    @staticmethod
    def _allocate_shared_buffer(
        exchange_group: ProcessGroup,
        size_in_bytes: int,
        *,
        zero_fill: bool,
        ipc: CudaRTLibrary,
    ) -> _OwnedSharedBuffer:
        local_ptr = ipc.cudaMalloc(size_in_bytes)
        if zero_fill:
            ipc.cudaMemset(local_ptr, 0, size_in_bytes)
        local_handle = ipc.cudaIpcGetMemHandleBytes(local_ptr)
        world_size = dist.get_world_size(group=exchange_group)
        rank = dist.get_rank(group=exchange_group)
        handles = _broadcast_gather_object(local_handle, exchange_group)

        peer_ptrs: list[int] = []
        remote_ptrs: list[int] = []
        for idx, handle in enumerate(handles):
            if idx == rank:
                peer_ptrs.append(local_ptr)
            else:
                remote_ptr = ipc.cudaIpcOpenMemHandleBytes(handle)
                peer_ptrs.append(remote_ptr)
                remote_ptrs.append(remote_ptr)
        if len(peer_ptrs) != world_size:
            raise RuntimeError("failed to gather IPC handles for all ranks")
        return _OwnedSharedBuffer(
            local_ptr=local_ptr,
            peer_ptrs=tuple(peer_ptrs),
            remote_ptrs=tuple(remote_ptrs),
        )

    @property
    def signal_ptrs(self) -> tuple[int, ...]:
        return self._signal_ptrs

    def should_allreduce(self, inp: torch.Tensor, *, graph_warmup: bool = False) -> bool:
        if self._closed:
            self._stats.record_check(inp, reason="closed")
            return False
        if inp.device != self.device:
            self._stats.record_check(inp, reason="device")
            return False
        if inp.dtype not in SUPPORTED_DTYPES:
            self._stats.record_check(inp, reason="dtype")
            return False
        inp_bytes = inp.numel() * inp.element_size()
        is_capturing = graph_warmup or _is_current_stream_capturing(self.device)
        if self.oneshot_graph_only and not is_capturing:
            self._stats.record_check(inp, reason="oneshot_graph_only")
            return False
        wants_registered_rsag = (
            self.rsag_min_size is not None
            and self.rsag_registered_enabled
            and inp_bytes >= self.rsag_min_size
            and inp_bytes > self.oneshot_route_max_size
            and (self.rsag_max_size is None or inp_bytes <= self.rsag_max_size)
            and (not self.rsag_graph_only or is_capturing)
            and (not is_capturing or self.rsag_graph_enabled)
        )
        if inp_bytes > self.max_size and not wants_registered_rsag:
            self._stats.record_check(inp, reason="size")
            return False
        if self.rsag_min_size is not None and inp_bytes > self.oneshot_route_max_size:
            if inp_bytes < self.rsag_min_size:
                self._stats.record_check(inp, reason="rsag_gap_size")
                return False
            if self.rsag_max_size is not None and inp_bytes > self.rsag_max_size:
                self._stats.record_check(inp, reason="rsag_max_size")
                return False
            if is_capturing and not self.rsag_graph_enabled:
                self._stats.record_check(inp, reason="rsag_capture")
                return False
            if self.rsag_graph_only and not is_capturing:
                self._stats.record_check(inp, reason="rsag_graph_only")
                return False
            if self._eager_ptrs is None and not self.rsag_registered_enabled:
                self._stats.record_check(inp, reason="rsag_no_route")
                return False
            if (
                self._eager_ptrs is not None
                and inp_bytes > self.eager_buffer_bytes
                and not self.rsag_registered_enabled
            ):
                self._stats.record_check(inp, reason="rsag_eager_buffer_size")
                return False
        elif (
            self._eager_ptrs is not None
            and not is_capturing
            and inp_bytes > self.eager_buffer_bytes
            and int(inp.data_ptr()) not in self._registered_input_ptrs
        ):
            self._stats.record_check(inp, reason="eager_buffer_size")
            return False
        if inp_bytes % 16 != 0:
            self._stats.record_check(inp, reason="alignment")
            return False
        if not _is_weak_contiguous(inp):
            self._stats.record_check(inp, reason="contiguity")
            return False
        self._stats.record_check(inp, reason="ok")
        return True

    def should_allreduce_inplace(self, inp: torch.Tensor) -> bool:
        if not self.inplace_rsag_enabled:
            return False
        if self.inplace_rsag_min_size is None:
            return False
        if _is_current_stream_capturing(self.device):
            return False
        registered_mode = self.inplace_rsag_registered_enabled
        if self._eager_ptrs is None and not registered_mode:
            return False
        if self._closed:
            self._stats.record_check(inp, reason="closed")
            return False
        if inp.device != self.device:
            self._stats.record_check(inp, reason="device")
            return False
        if inp.dtype not in SUPPORTED_DTYPES:
            self._stats.record_check(inp, reason="dtype")
            return False
        inp_bytes = int(inp.numel() * inp.element_size())
        if registered_mode:
            if self.inplace_rsag_max_size is not None and inp_bytes > self.inplace_rsag_max_size:
                self._stats.record_check(inp, reason="inplace_rsag_max_size")
                return False
        elif inp_bytes > self.max_size:
            self._stats.record_check(inp, reason="size")
            return False
        if inp_bytes < self.inplace_rsag_min_size:
            return False
        if inp_bytes <= self.oneshot_route_max_size:
            return False
        if inp_bytes > self.eager_buffer_bytes and not registered_mode:
            return False
        if inp_bytes % 16 != 0:
            self._stats.record_check(inp, reason="alignment")
            return False
        if not _is_weak_contiguous(inp):
            self._stats.record_check(inp, reason="contiguity")
            return False
        if registered_mode:
            self._stats.record_check(inp, reason="ok")
            return True
        return self.should_allreduce(inp)

    def register_buffer(self, peer_input_ptrs: Sequence[int]) -> None:
        if self._closed:
            raise RuntimeError("runtime is closed")
        if len(peer_input_ptrs) != self.world_size:
            raise ValueError("peer_input_ptrs must match world size")
        ptrs = tuple(int(ptr) for ptr in peer_input_ptrs)
        local_ptr = ptrs[self.rank]
        existing = self._registered_input_ptrs.get(local_ptr)
        if existing is not None:
            if existing != ptrs:
                raise ValueError("input pointer is already registered with different peer_input_ptrs")
            return
        self._ext.register_buffer(self._ptr, list(ptrs))
        self._registered_input_ptrs[local_ptr] = ptrs

    def register_tensor(self, inp: torch.Tensor) -> tuple[int, ...]:
        if self._closed:
            raise RuntimeError("runtime is closed")
        if self.exchange_group is None:
            raise ValueError("exchange_group is required to register an input tensor")
        if self._ipc is None:
            raise RuntimeError("CUDA IPC runtime is required to register an input tensor")
        if inp.device != self.device:
            raise ValueError(f"input device {inp.device} does not match runtime device {self.device}")
        if not _is_weak_contiguous(inp):
            raise ValueError("input tensor must be weak-contiguous")

        local_ptr = int(inp.data_ptr())
        existing = self._registered_input_ptrs.get(local_ptr)
        if existing is not None:
            self._stats.record_registration(inp, mode="ptr_cache_hit")
            return existing

        started = time.perf_counter()
        handle, offset = self._ext.get_tensor_ipc_meta(inp)
        handle_bytes = bytes(handle)
        local_offset = int(offset)
        local_base = local_ptr - local_offset
        symmetric_mode = os.getenv("B12X_PCIE_REGISTER_SYMMETRIC_OFFSETS", "0").strip().lower()
        symmetric_enabled = symmetric_mode not in {"", "0", "false", "no", "off"}
        trust_symmetric = symmetric_mode in {"trust", "trusted", "unsafe"}
        peer_bases = self._registered_peer_bases_by_handle.get(handle_bytes)
        if (
            symmetric_enabled
            and peer_bases is not None
            and handle_bytes not in self._nonsymmetric_offset_handles
            and (trust_symmetric or handle_bytes in self._symmetric_offset_handles)
        ):
            peer_ptrs = list(peer_bases)
            peer_ptrs[self.rank] = local_base
            ptrs = tuple(int(base) + local_offset for base in peer_ptrs)
            self.register_buffer(ptrs)
            self._stats.record_registration(
                inp,
                mode="base_offset_fast",
                elapsed_s=time.perf_counter() - started,
            )
            return ptrs

        all_meta = _broadcast_gather_object((list(handle), int(offset)), self.exchange_group)
        peer_ptrs: list[int] = []
        peer_bases_for_handle: list[int] = []
        remote_bases: list[int] = []
        peer_offsets: list[int] = []
        for index, (peer_handle, peer_offset) in enumerate(all_meta):
            peer_offsets.append(int(peer_offset))
            if index == self.rank:
                peer_ptrs.append(local_ptr)
                peer_bases_for_handle.append(local_base)
            else:
                peer_handle_bytes = bytes(peer_handle)
                remote_base = self._opened_remote_bases.get(peer_handle_bytes)
                if remote_base is None:
                    remote_base = self._ipc.cudaIpcOpenMemHandleBytes(peer_handle_bytes)
                    self._opened_remote_bases[peer_handle_bytes] = remote_base
                    remote_bases.append(remote_base)
                peer_bases_for_handle.append(remote_base)
                peer_ptrs.append(remote_base + int(peer_offset))

        ptrs = tuple(peer_ptrs)
        self._registered_peer_bases_by_handle[handle_bytes] = tuple(peer_bases_for_handle)
        if symmetric_enabled:
            if trust_symmetric or all(peer_offset == local_offset for peer_offset in peer_offsets):
                self._symmetric_offset_handles.add(handle_bytes)
                mode = "broadcast_base_seed_symmetric"
            else:
                self._nonsymmetric_offset_handles.add(handle_bytes)
                mode = "broadcast_base_seed_nonsymmetric"
        else:
            mode = "broadcast"
        self.register_buffer(ptrs)
        self._registered_remote_input_bases[local_ptr] = tuple(remote_bases)
        self._stats.record_registration(
            inp,
            mode=mode,
            elapsed_s=time.perf_counter() - started,
        )
        return ptrs

    def get_graph_buffer_ipc_meta(self) -> tuple[list[int], list[int]]:
        if self._closed:
            raise RuntimeError("runtime is closed")
        handle, offsets = self._ext.get_graph_buffer_ipc_meta(self._ptr)
        return list(handle), list(offsets)

    def register_graph_buffers_from_ranks(
        self,
        handles: Sequence[Sequence[int]],
        offsets: Sequence[Sequence[int]],
    ) -> None:
        if self._closed:
            raise RuntimeError("runtime is closed")
        if len(handles) != self.world_size:
            raise ValueError("handles must match world size")
        if len(offsets) != self.world_size:
            raise ValueError("offsets must match world size")
        self._ext.register_graph_buffers(
            self._ptr,
            [list(map(int, handle)) for handle in handles],
            [list(map(int, rank_offsets)) for rank_offsets in offsets],
        )

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        peer_input_ptrs: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("runtime is closed")
        if inp.device != self.device:
            raise ValueError(f"input device {inp.device} does not match runtime device {self.device}")
        if not self.should_allreduce(inp):
            raise ValueError(
                "input does not satisfy device/dtype/size/alignment/contiguity requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )

        if out is None:
            out = torch.empty_like(inp)
        if out.device != inp.device:
            raise ValueError("output tensor must be on the same device as the input")
        if out.shape != inp.shape or out.dtype != inp.dtype:
            raise ValueError("output tensor must match input shape and dtype")
        if not _is_weak_contiguous(out):
            raise ValueError("output tensor must be weak-contiguous")

        local_ptr = int(inp.data_ptr())
        if peer_input_ptrs is not None:
            if len(peer_input_ptrs) != self.world_size:
                raise ValueError("peer_input_ptrs must match world size")
            ptrs = tuple(int(ptr) for ptr in peer_input_ptrs)
            if ptrs[self.rank] != local_ptr:
                raise ValueError("peer_input_ptrs[self.rank] must match inp.data_ptr()")
            self.register_buffer(ptrs)
            mode = "explicit_registered"
        elif local_ptr in self._registered_input_ptrs:
            mode = "registered"
        elif self._eager_ptrs is None and local_ptr not in self._registered_input_ptrs:
            raise ValueError(
                "peer_input_ptrs are required unless eager IPC buffers are configured "
                "or this input was already registered"
            )
        else:
            mode = "graph_registered" if _is_current_stream_capturing(self.device) else "eager_dbuf"

        inp_bytes = int(inp.numel() * inp.element_size())
        is_capturing = _is_current_stream_capturing(self.device)
        use_registered_rsag = (
            self.rsag_min_size is not None
            and self.rsag_registered_enabled
            and inp_bytes >= self.rsag_min_size
            and inp_bytes > self.oneshot_route_max_size
            and peer_input_ptrs is None
            and (not self.rsag_graph_only or is_capturing)
            and (not is_capturing or self.rsag_graph_enabled)
        )
        use_buffered_rsag = (
            self.rsag_min_size is not None
            and inp_bytes >= self.rsag_min_size
            and inp_bytes > self.oneshot_route_max_size
            and self._eager_ptrs is not None
            and peer_input_ptrs is None
            and not _is_current_stream_capturing(self.device)
            and not use_registered_rsag
        )
        if use_registered_rsag:
            mode = (
                "rsag_registered_graph"
                if is_capturing
                else "rsag_registered_dynamic"
            )
        if use_buffered_rsag:
            mode = "rsag_buffered"
        self._stats.record_call(inp, mode=mode)
        if use_registered_rsag:
            return self.all_reduce_rsag(inp, out=out)
        if use_buffered_rsag:
            self._ext.all_reduce_rsag_buffered(
                self._ptr,
                inp,
                out,
                self.threads,
                self.block_limit,
                self.grid_barrier_enabled,
            )
            return out

        self._ext.all_reduce(
            self._ptr,
            inp,
            out,
            0,
            0,
            self.threads,
            self.block_limit,
            peer_input_ptrs is not None or mode == "registered",
            self.grid_barrier_enabled,
        )
        return out

    def all_reduce_inplace(self, inp: torch.Tensor) -> torch.Tensor:
        if not self.should_allreduce_inplace(inp):
            raise ValueError(
                "input does not satisfy in-place RSAG requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if self.inplace_rsag_registered_enabled:
            return self.all_reduce_rsag_inplace(inp)
        self._stats.record_call(inp, mode="rsag_buffered_inplace")
        self._ext.all_reduce_rsag_buffered(
            self._ptr,
            inp,
            inp,
            self.threads,
            self.block_limit,
            self.grid_barrier_enabled,
        )
        return inp

    def all_reduce_rsag_inplace(self, inp: torch.Tensor) -> torch.Tensor:
        """Run zero-copy registered RSAG directly into ``inp``.

        The RSAG kernel is safe for this specific aliasing pattern: phase 1
        reduces each element only on its owning rank before writing that same
        element, and phase 2 starts after all ranks have completed phase 1.
        """

        if not self.should_allreduce_inplace(inp):
            raise ValueError(
                "input does not satisfy in-place registered RSAG requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if not self.inplace_rsag_registered_enabled:
            raise ValueError("in-place registered RSAG is not enabled")
        if self.exchange_group is None:
            raise ValueError("exchange_group is required for in-place registered RSAG")
        if _is_current_stream_capturing(self.device):
            raise ValueError("in-place registered RSAG is not CUDA graph capturable")

        local_ptr = int(inp.data_ptr())
        if local_ptr not in self._registered_input_ptrs:
            self.register_tensor(inp)

        self._stats.record_call(inp, mode="rsag_registered_inplace")
        self._ext.all_reduce_rsag(
            self._ptr,
            inp,
            inp,
            self.threads,
            self.block_limit,
        )
        return inp

    def all_reduce_rsag(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        peer_input_ptrs: Optional[Sequence[int]] = None,
        peer_output_ptrs: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Run the opt-in reduce-scatter/all-gather PCIe allreduce path.

        This path is intended for large, stable BF16/FP16/FP32 tensors whose
        input and output buffers can be registered with CUDA IPC before the hot
        loop. The default ``all_reduce`` route remains unchanged while this is
        benchmarked.
        """

        if self._closed:
            raise RuntimeError("runtime is closed")
        if inp.device != self.device:
            raise ValueError(f"input device {inp.device} does not match runtime device {self.device}")
        if not self.should_allreduce(inp):
            raise ValueError(
                "input does not satisfy device/dtype/size/alignment/contiguity requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )

        if out is None:
            out = torch.empty_like(inp)
        if out.device != inp.device:
            raise ValueError("output tensor must be on the same device as the input")
        if out.shape != inp.shape or out.dtype != inp.dtype:
            raise ValueError("output tensor must match input shape and dtype")
        if not _is_weak_contiguous(out):
            raise ValueError("output tensor must be weak-contiguous")
        if int(out.data_ptr()) == int(inp.data_ptr()):
            raise ValueError("all_reduce_rsag requires distinct input and output tensors")
        is_capturing = _is_current_stream_capturing(self.device)
        if is_capturing and not self.rsag_graph_enabled:
            raise ValueError("all_reduce_rsag requires B12X_PCIE_RSAG_GRAPH=1 during CUDA graph capture")

        local_input_ptr = int(inp.data_ptr())
        local_output_ptr = int(out.data_ptr())

        if is_capturing:
            # The C++ extension records input/output graph pointers during
            # capture and register_graph_buffers() fills their cross-rank
            # RankData after capture. Avoid host-side IPC registration here.
            pass
        elif peer_input_ptrs is not None:
            if len(peer_input_ptrs) != self.world_size:
                raise ValueError("peer_input_ptrs must match world size")
            input_ptrs = tuple(int(ptr) for ptr in peer_input_ptrs)
            if input_ptrs[self.rank] != local_input_ptr:
                raise ValueError("peer_input_ptrs[self.rank] must match inp.data_ptr()")
            self.register_buffer(input_ptrs)
        elif local_input_ptr not in self._registered_input_ptrs:
            self.register_tensor(inp)

        if is_capturing:
            pass
        elif peer_output_ptrs is not None:
            if len(peer_output_ptrs) != self.world_size:
                raise ValueError("peer_output_ptrs must match world size")
            output_ptrs = tuple(int(ptr) for ptr in peer_output_ptrs)
            if output_ptrs[self.rank] != local_output_ptr:
                raise ValueError("peer_output_ptrs[self.rank] must match out.data_ptr()")
            self.register_buffer(output_ptrs)
        elif local_output_ptr not in self._registered_input_ptrs:
            self.register_tensor(out)

        self._stats.record_call(inp, mode="rsag_registered")
        self._ext.all_reduce_rsag(
            self._ptr,
            inp,
            out,
            self.threads,
            self.block_limit,
            self.grid_barrier_enabled,
        )
        return out

    def all_reduce_rsag_buffered(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run RSAG through the runtime-owned eager IPC buffers."""

        if self._closed:
            raise RuntimeError("runtime is closed")
        if self._eager_ptrs is None:
            raise ValueError("all_reduce_rsag_buffered requires eager IPC buffers")
        if _is_current_stream_capturing(self.device):
            raise ValueError("all_reduce_rsag_buffered is not CUDA graph capturable")
        if inp.device != self.device:
            raise ValueError(f"input device {inp.device} does not match runtime device {self.device}")
        if not self.should_allreduce(inp):
            raise ValueError(
                "input does not satisfy device/dtype/size/alignment/contiguity requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )

        if out is None:
            out = torch.empty_like(inp)
        if out.device != inp.device:
            raise ValueError("output tensor must be on the same device as the input")
        if out.shape != inp.shape or out.dtype != inp.dtype:
            raise ValueError("output tensor must match input shape and dtype")
        if not _is_weak_contiguous(out):
            raise ValueError("output tensor must be weak-contiguous")

        self._stats.record_call(inp, mode="rsag_buffered")
        self._ext.all_reduce_rsag_buffered(
            self._ptr,
            inp,
            out,
            self.threads,
            self.block_limit,
            self.grid_barrier_enabled,
        )
        return out

    @contextmanager
    def capture(self):
        if self.exchange_group is None:
            raise ValueError("exchange_group is required for CUDA graph capture registration")
        try:
            yield
        finally:
            self.register_graph_buffers()

    def register_graph_buffers(self) -> None:
        if self.exchange_group is None:
            raise ValueError("exchange_group is required to register graph buffers")
        local_meta = self.get_graph_buffer_ipc_meta()
        all_meta = _broadcast_gather_object(local_meta, self.exchange_group)
        self.register_graph_buffers_from_ranks(
            [entry[0] for entry in all_meta],
            [entry[1] for entry in all_meta],
        )

    def _bench_graph_latency(
        self,
        size_bytes: int,
        nccl_group: ProcessGroup,
        stream: torch.cuda.Stream,
        warmup: int,
        iters: int,
    ) -> tuple[float, float]:
        if self.exchange_group is None:
            raise ValueError("exchange_group is required for graph-based autotuning")

        numel = size_bytes // torch.tensor([], dtype=torch.bfloat16).element_size()
        device = self.device

        def run_custom() -> float:
            with torch.cuda.stream(stream):
                graph_inp = torch.ones(numel, dtype=torch.bfloat16, device=device)
                graph_out = torch.zeros_like(graph_inp)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._ext.all_reduce(
                    self._ptr,
                    graph_inp,
                    graph_out,
                    0,
                    0,
                    self.threads,
                    self.block_limit,
                    False,
                    self.grid_barrier_enabled,
                )
            self.register_graph_buffers()
            dist.barrier(group=nccl_group)
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    graph.replay()
            stream.synchronize()
            start = time.perf_counter()
            with torch.cuda.stream(stream):
                for _ in range(iters):
                    graph.replay()
            stream.synchronize()
            return (time.perf_counter() - start) / iters * 1e6

        def run_nccl() -> float:
            with torch.cuda.stream(stream):
                graph_inp = torch.ones(numel, dtype=torch.bfloat16, device=device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                dist.all_reduce(graph_inp, group=nccl_group)
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    graph.replay()
            stream.synchronize()
            start = time.perf_counter()
            with torch.cuda.stream(stream):
                for _ in range(iters):
                    graph.replay()
            stream.synchronize()
            return (time.perf_counter() - start) / iters * 1e6

        custom_runs = sorted(run_custom() for _ in range(3))
        nccl_runs = sorted(run_nccl() for _ in range(3))
        return custom_runs[1], nccl_runs[1]

    def find_crossover_size(
        self,
        nccl_group: ProcessGroup,
        *,
        ceiling_bytes: int = AUTOTUNE_CEILING,
        fine_step_bytes: int = AUTOTUNE_FINE_STEP,
        warmup: int = 100,
        iters: int = 1000,
    ) -> int:
        if self.device.type != "cuda":
            raise ValueError("autotune requires a CUDA device")
        bench_stream = torch.cuda.Stream(device=self.device)
        ceiling_bytes = _env_size("B12X_PCIE_ONESHOT_AUTOTUNE_CEILING", ceiling_bytes)
        crossover, results = _compute_crossover_size(
            lambda size_bytes: self._bench_graph_latency(
                size_bytes,
                nccl_group,
                bench_stream,
                warmup,
                iters,
            ),
            ceiling_bytes=ceiling_bytes,
            fine_step_bytes=fine_step_bytes,
        )
        self.max_size = crossover

        if self.rank == 0:
            def fmt_size(size_bytes: int) -> str:
                if size_bytes >= 1024 * 1024:
                    return f"{size_bytes // (1024 * 1024)}MB"
                if size_bytes >= 1024:
                    return f"{size_bytes // 1024}KB"
                return f"{size_bytes}B"

            lines = [f"[PCIe oneshot allreduce] Crossover benchmark ({self.world_size} GPUs, bf16):"]
            for result in results:
                lines.append(
                    f"  {fmt_size(result.size_bytes):>6s}:  custom {result.custom_us:6.1f} us  "
                    f"vs  NCCL {result.nccl_us:6.1f} us  -> {result.winner} wins"
                )
            lines.append(
                f"  Setting max_size = {fmt_size(crossover)} (last size where custom AR wins)"
            )
            logger.info("\n".join(lines))
        return crossover

    def close(self) -> None:
        if self._closed:
            return
        self._stats.flush()
        self._closed = True
        if getattr(self, "_ptr", 0):
            self._ext.dispose(self._ptr)
            self._ptr = 0
        for bases in self._registered_remote_input_bases.values():
            for ptr in bases:
                if self._ipc is not None:
                    self._ipc.cudaIpcCloseMemHandle(ptr)
        for shared in self._owned_buffers:
            for ptr in shared.remote_ptrs:
                if self._ipc is not None:
                    self._ipc.cudaIpcCloseMemHandle(ptr)
            if self._ipc is not None:
                self._ipc.cudaFree(shared.local_ptr)
        self._owned_buffers.clear()
        self._registered_input_ptrs.clear()
        self._registered_remote_input_bases.clear()
        self._registered_peer_bases_by_handle.clear()
        self._symmetric_offset_handles.clear()
        self._nonsymmetric_offset_handles.clear()
        self._opened_remote_bases.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "PCIeOneshotAllReduce",
    "SUPPORTED_WORLD_SIZES",
    "parse_pcie_oneshot_max_size",
]
