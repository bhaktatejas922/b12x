"""Monkey-patch sglang allreduce dispatch to use the b12x PCIe oneshot kernel.

Activated by setting ``B12X_USE_PCIE_AR=1`` in the environment.  When activated,
``apply_dsv4_allreduce_patch()`` replaces

* ``sglang.srt.distributed.communication_op.tensor_model_parallel_all_reduce``
* ``sglang.srt.distributed.parallel_state.GroupCoordinator.all_reduce``
* ``sglang.srt.distributed.parallel_state.GroupCoordinator.graph_capture``

so that BF16 allreduces on (T, 4096) are handled by
:class:`b12x.distributed.PCIeOneshotAllReduce` for DSv4 graph-bucketed decode
and EAGLE draft/verify rows.  Production bs64 with draft_tokens=4 reaches
256x4096, so these rows stay on the B12X path instead of alternating between
custom AR and NCCL in the same hot step.  All other shapes/dtypes fall through
to the original NCCL/sglang path.

v2 changes (track-A v2):
- The graph_capture wrapper now PRE-INITIALISES the b12x runtime and PRE-WARMS
  the kernel for every (shape, dtype) we expect inside graph capture.  This
  drains all IPC handle exchanges, JIT compilation and ``cudaMalloc``s out of
  the capture window, so capture never touches NCCL or allocator paths that
  invalidate ``cudaStreamCaptureStatus``.
- A persistent output-buffer pool is allocated up-front (one BF16 tensor of
  ``max_bs * 4096`` per shape) and reused on the patched call.  If a request
  arrives during capture for a shape we did NOT pre-warm, we fall through to
  the original NCCL path instead of allocating a new buffer.
- ``B12X_PCIE_AR_PREWARM_SHAPES`` env var controls additional shapes warmed
  before capture.  DSv4 graph and EAGLE draft rows are always appended, so an
  old short env list cannot leave 96/128/256 cold.
- ``B12X_USE_PCIE_AR_NOGRAPH=1`` remains as a final fallback that disables
  b12x while a stream is being captured.
- ``B12X_PCIE_AR_END_BARRIER=1`` is the production default so a custom AR call
  cannot leave peer scratch live when the next larger shape falls back to NCCL.

The patch is idempotent (safe to call repeatedly) and tolerant of sglang or
torch.distributed not being initialized yet — the b12x runtime is constructed
lazily on the first eligible call.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
from pathlib import Path
import signal
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.distributed import ProcessGroup

from b12x.distributed.pcie_oneshot import (
    PCIeOneshotAllReduce,
    SUPPORTED_WORLD_SIZES,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration knobs
# ---------------------------------------------------------------------------

# Hidden dimensions for DSv4-Flash decode allreduces.  Prologue/MQA path uses
# 4096; MoE intermediate paths surface 2048 and 7168.
_DSV4_HIDDEN = 4096
_DSV4_HIDDENS_FAST_PATH = (4096,)
# Maximum number of rows accepted on the DSv4 fast path. EAGLE draft/verify
# all-reduces use graph bucket rows multiplied by speculative draft tokens. For
# the production bs64, draft_tokens=4 contract, the largest live shape is
# 256x4096 BF16. TP4 graph replay microbenches cover 96 and 256 rows with rank
# skew before this path is promoted.
_DSV4_MAX_TOKENS = 256
_DSV4_EXTENDED_MAX_TOKENS = 256
# Default eager-buffer size — needs to fit the largest fast-path AR.
# 256 tokens * 4096 hidden * 2 bytes BF16 = 2 MB. Use 4 MB for alignment and
# narrow diagnostic shape growth without reallocating in graph paths.
_DEFAULT_EAGER_BYTES = 4 * 1024 * 1024  # 4 MB

# Module-level latch / singletons so that the patch is idempotent and the b12x
# runtime survives across all workers in a single process.
_PATCH_LOCK = threading.Lock()
_PATCH_APPLIED = False
_RUNTIME_LOCK = threading.Lock()
_RUNTIMES: dict[Tuple[int, int, int], "_RuntimeBundle"] = {}
_EXCHANGE_GROUPS: dict[int, ProcessGroup] = {}

_ENV_ENABLE = "B12X_USE_PCIE_AR"
_ENV_ENABLE_NOGRAPH = "B12X_USE_PCIE_AR_NOGRAPH"
_ENV_VERBOSE = "B12X_PCIE_AR_VERBOSE"
_ENV_PREWARM = "B12X_PCIE_AR_PREWARM_SHAPES"
_ENV_MAX_TOKENS = "B12X_PCIE_AR_MAX_TOKENS"
_ENV_FUSED_MHC_POST = "B12X_USE_PCIE_AR_MHC_POST"
_ENV_FUSED_MHC_HC = "B12X_PCIE_AR_MHC_POST_HC"
_ENV_TRACE_PATH = "B12X_PCIE_AR_TRACE_PATH"
_ENV_ALLOW_T64 = "B12X_PCIE_AR_ALLOW_T64"
_ENV_END_BARRIER = "B12X_PCIE_AR_END_BARRIER"
_BASE_GRAPH_ROWS = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    12,
    14,
    16,
    20,
    24,
    28,
    32,
    40,
    48,
    56,
    64,
)
_EAGLE_DRAFT_ROWS = tuple(rows * 4 for rows in (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64))
_DEFAULT_PREWARM_ROWS = tuple(dict.fromkeys((*_BASE_GRAPH_ROWS, *_EAGLE_DRAFT_ROWS)))
_DEFAULT_PREWARM = ";".join(f"{rows},{_DSV4_HIDDEN}" for rows in _DEFAULT_PREWARM_ROWS)
_EAGER_OUTPUT_SLOTS = 4
_TRACE_LOCK = threading.Lock()
_TRACE_COUNTS: dict[Tuple[str, Tuple[int, ...], str, bool], int] = {}
_TRACE_REGISTERED = False
_TRACE_WRITTEN = False


def _verbose() -> bool:
    return os.environ.get(_ENV_VERBOSE, "0") in ("1", "true", "yes")


def _enabled() -> bool:
    return os.environ.get(_ENV_ENABLE, "0") in ("1", "true", "yes")


def _trace_path() -> str:
    return os.environ.get(_ENV_TRACE_PATH, "").strip()


def _trace_output_path(raw: str) -> Path:
    path = Path(raw)
    rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "x"
    name = f"b12x_pcie_ar_trace.rank{rank}.pid{os.getpid()}.json"
    if path.suffix == ".json":
        return path.with_name(f"{path.stem}.rank{rank}.pid{os.getpid()}{path.suffix}")
    return path / name


def _trace_event_output_path(raw: str) -> Path:
    path = Path(raw)
    rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "x"
    name = f"b12x_pcie_ar_trace.rank{rank}.pid{os.getpid()}.jsonl"
    if path.suffix == ".jsonl":
        return path.with_name(f"{path.stem}.rank{rank}.pid{os.getpid()}{path.suffix}")
    if path.suffix == ".json":
        return path.with_name(f"{path.stem}.rank{rank}.pid{os.getpid()}.events.jsonl")
    return path / name


def _append_trace_event(reason: str, inp: torch.Tensor, *, capturing: bool) -> None:
    raw = _trace_path()
    if not raw:
        return
    try:
        output = _trace_event_output_path(raw)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "rank": os.environ.get("RANK"),
            "local_rank": os.environ.get("LOCAL_RANK"),
            "time": time.time(),
            "reason": reason,
            "shape": [int(dim) for dim in inp.shape],
            "dtype": str(inp.dtype),
            "capturing": bool(capturing),
        }
        if inp.device.type == "cuda":
            try:
                payload["stream"] = int(torch.cuda.current_stream(inp.device).cuda_stream)
            except Exception:  # noqa: BLE001
                pass
        with output.open("a") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("[b12x AR] failed to append trace event: %s", exc)


def _flush_trace() -> None:
    global _TRACE_WRITTEN
    raw = _trace_path()
    if not raw or _TRACE_WRITTEN:
        return
    with _TRACE_LOCK:
        if _TRACE_WRITTEN:
            return
        rows = [
            {
                "reason": reason,
                "shape": list(shape),
                "dtype": dtype,
                "capturing": capturing,
                "count": count,
            }
            for (reason, shape, dtype, capturing), count in sorted(_TRACE_COUNTS.items())
        ]
        _TRACE_WRITTEN = True
    try:
        output = _trace_output_path(raw)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "rank": os.environ.get("RANK"),
            "local_rank": os.environ.get("LOCAL_RANK"),
            "time": time.time(),
            "counts": rows,
        }
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("[b12x AR] failed to write trace: %s", exc)


def _record_trace(reason: str, inp: torch.Tensor, *, capturing: bool) -> None:
    global _TRACE_REGISTERED
    if not _trace_path():
        return
    if not _TRACE_REGISTERED:
        atexit.register(_flush_trace)
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                try:
                    previous = signal.getsignal(signum)

                    def _handler(sig, frame, prev=previous):  # noqa: ANN001
                        _flush_trace()
                        if callable(prev):
                            prev(sig, frame)
                        raise SystemExit(128 + int(sig))

                    signal.signal(signum, _handler)
                except Exception:  # noqa: BLE001
                    pass
        _TRACE_REGISTERED = True
    key = (reason, tuple(int(dim) for dim in inp.shape), str(inp.dtype), bool(capturing))
    with _TRACE_LOCK:
        _TRACE_COUNTS[key] = _TRACE_COUNTS.get(key, 0) + 1
    _append_trace_event(reason, inp, capturing=capturing)


def _fused_mhc_post_enabled() -> bool:
    return os.environ.get(_ENV_FUSED_MHC_POST, "0") in ("1", "true", "yes")


def _allow_t64() -> bool:
    # Backward-compatible diagnostic hook. The production DSv4 ceiling is now
    # 256 rows, so this no longer broadens the default gate.
    return os.environ.get(_ENV_ALLOW_T64, "0") in ("1", "true", "yes")


def _fused_mhc_hc() -> int:
    raw = os.environ.get(_ENV_FUSED_MHC_HC)
    if raw is None:
        return 4
    try:
        value = int(raw)
    except ValueError:
        return 4
    return max(1, value)


def _max_tokens() -> int:
    raw = os.environ.get(_ENV_MAX_TOKENS)
    default = _DSV4_MAX_TOKENS
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    eager_limit = _DEFAULT_EAGER_BYTES // (_DSV4_HIDDEN * 2)
    hard_limit = _DSV4_EXTENDED_MAX_TOKENS
    # This env var may narrow the fast path for diagnostics, but it must not
    # raise the standalone oneshot path beyond the graph-tested production
    # ceiling.
    return max(1, min(value, hard_limit, eager_limit))


def _graph_disabled() -> bool:
    """If set, b12x AR is only used in eager mode (no graph capture)."""
    return os.environ.get(_ENV_ENABLE_NOGRAPH, "0") in ("1", "true", "yes")


def _end_barrier_enabled() -> bool:
    """Keep custom AR safe when serving mixes B12X AR with NCCL fallbacks."""

    return os.environ.get(_ENV_END_BARRIER, "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _parse_prewarm_shapes(value: Optional[str]) -> List[Tuple[int, int]]:
    """Parse ``"T1,H1;T2,H2;..."`` into a list of (T, H) shapes.

    Empty / malformed entries are silently skipped.  Always returns a list
    deduplicated in input order.
    """
    text = (value if value is not None else _DEFAULT_PREWARM).strip()
    if not text:
        return []
    seen: set[Tuple[int, int]] = set()
    out: List[Tuple[int, int]] = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(",")
        if len(parts) != 2:
            continue
        try:
            t = int(parts[0])
            h = int(parts[1])
        except ValueError:
            continue
        if t <= 0 or h <= 0:
            continue
        key = (t, h)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _is_fast_shape(shape: Tuple[int, ...], element_size: int) -> bool:
    if len(shape) < 1:
        return False
    last = shape[-1]
    if last not in _DSV4_HIDDENS_FAST_PATH:
        return False
    rows = 1
    for s in shape[:-1]:
        rows *= s
    if rows == 0 or rows > _max_tokens():
        return False
    if rows * last * element_size > _DEFAULT_EAGER_BYTES:
        return False
    return True


def _append_required_prewarm_shapes(shapes: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Ensure DSv4 graph and EAGLE draft rows are warm even with old env lists."""

    seen = set(shapes)
    for rows in _DEFAULT_PREWARM_ROWS:
        shape = (rows, _DSV4_HIDDEN)
        if shape not in seen:
            shapes.append(shape)
            seen.add(shape)
    return shapes


def _capture_prewarm_shapes(value: Optional[str]) -> List[Tuple[int, int]]:
    """Return graph-capture warmup shapes that are eligible for oneshot AR.

    Warmup happens before capture, but warming unsupported rows is still
    misleading and can leave output buffers around for shapes the production
    predicate must not use. Always append the graph-bucket and EAGLE draft rows
    that DSv4 can replay, because older production envs may provide a short
    ``B12X_PCIE_AR_PREWARM_SHAPES`` list that omits 96/128/256.
    """
    shapes = _append_required_prewarm_shapes(_parse_prewarm_shapes(value))
    if (1, _DSV4_HIDDEN) not in shapes:
        shapes = [(1, _DSV4_HIDDEN), *shapes]
    element_size = torch.tensor([], dtype=torch.bfloat16).element_size()
    return [shape for shape in shapes if _is_fast_shape(shape, element_size)]


# ---------------------------------------------------------------------------
# Runtime bundle: caches a PCIeOneshotAllReduce per (group, world_size, device)
# plus a per-shape persistent output buffer pool.
# ---------------------------------------------------------------------------


class _RuntimeBundle:
    """Owns a :class:`PCIeOneshotAllReduce` plus persistent output and input
    buffer pools keyed by ``(shape, dtype)``.

    Buffers are pre-allocated by :meth:`warmup` BEFORE graph capture begins so
    that the patched ``all_reduce`` call performs zero allocations even under
    ``cudaStreamCaptureStatusActive``.
    """

    def __init__(self, runtime: PCIeOneshotAllReduce):
        # `runtime` is the graph/capture runtime.  CUDA graph replay is not
        # visible to Python, so eager collectives must not share its signal
        # counters or output buffers.
        self.runtime = runtime
        self._eager_runtime: Optional[PCIeOneshotAllReduce] = None
        self._eager_runtime_lock = threading.Lock()
        # Output-buffer pool keyed by ``(shape, dtype)``.  Allocated up front
        # by :meth:`warmup` so subsequent allreduce calls can reuse a stable
        # device pointer (critical for cuda graph replay).
        self._out_pool: Dict[Tuple[Tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._eager_out_pool: Dict[
            Tuple[Tuple[int, ...], torch.dtype], Tuple[torch.Tensor, ...]
        ] = {}
        self._eager_out_next_slot: Dict[Tuple[Tuple[int, ...], torch.dtype], int] = {}
        self._mhc_out_pool: Dict[
            Tuple[Tuple[int, ...], torch.dtype], Tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._mhc_out_next_slot: Dict[Tuple[Tuple[int, ...], torch.dtype], int] = {}
        self._eager_mhc_out_pool: Dict[
            Tuple[Tuple[int, ...], torch.dtype], Tuple[torch.Tensor, ...]
        ] = {}
        self._eager_mhc_out_next_slot: Dict[Tuple[Tuple[int, ...], torch.dtype], int] = {}
        # Persistent input scratch pool used during warmup so the kernel JITs
        # and registers IPC handles against device pointers that survive past
        # the warmup function.  Keeping these alive also guarantees that the
        # eager dbuf machinery has live peer pointers for the duration of the
        # patch.
        self._warmup_inputs: Dict[Tuple[Tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._warmup_done: set[Tuple[Tuple[int, ...], torch.dtype]] = set()
        self._eager_warmup_done: set[Tuple[Tuple[int, ...], torch.dtype]] = set()
        self._lock = threading.Lock()
        self._collective_lock = threading.Lock()
        self._comm_stream: Optional[torch.cuda.Stream] = None
        self._last_collective_event: Optional[torch.cuda.Event] = None
        self._event_refs: deque[torch.cuda.Event] = deque(maxlen=256)

    def ensure_eager_runtime(self) -> PCIeOneshotAllReduce:
        """Return a runtime reserved for non-captured eager collectives."""

        runtime = self._eager_runtime
        if runtime is not None:
            return runtime
        with self._eager_runtime_lock:
            runtime = self._eager_runtime
            if runtime is not None:
                return runtime
            exchange_group = self.runtime.exchange_group
            if exchange_group is None:
                raise RuntimeError("eager PCIe AR runtime requires an exchange group")
            runtime = _create_pcie_runtime(exchange_group, self.runtime.device)
            self._eager_runtime = runtime
            return runtime

    def _get_comm_stream(self) -> torch.cuda.Stream:
        if self._comm_stream is None:
            self._comm_stream = torch.cuda.Stream(device=self.runtime.device)
        return self._comm_stream

    def _remember_event(self, event: torch.cuda.Event) -> None:
        self._last_collective_event = event
        self._event_refs.append(event)

    def run_all_reduce_ordered(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        """Launch eager PCIe AR on one ordered stream.

        SGLang can issue DSv4 target/draft/verify work from different CUDA
        streams.  PCIe oneshot AR and NCCL fallbacks are both TP collectives, so
        eager calls must share one per-rank ordering timeline.  Captured CUDA
        graphs keep their captured stream order and do not use this eager fence.
        """

        if torch.cuda.is_current_stream_capturing():
            self.runtime.all_reduce(inp, out=out)
            return
        runtime = self.ensure_eager_runtime()

        device = inp.device
        with self._collective_lock:
            current = torch.cuda.current_stream(device)
            if self._last_collective_event is not None:
                current.wait_event(self._last_collective_event)

            ready = torch.cuda.Event()
            done = torch.cuda.Event()
            ready.record(current)
            comm_stream = self._get_comm_stream()
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ready)
                runtime.all_reduce(inp, out=out)
                done.record(comm_stream)
            current.wait_event(done)
            self._remember_event(done)

    def run_mhc_post_ordered(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        *,
        out: torch.Tensor,
    ) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing():
            return self.runtime.all_reduce_mhc_post(
                inp,
                residual,
                post,
                comb,
                out=out,
            )
        runtime = self.ensure_eager_runtime()

        device = inp.device
        with self._collective_lock:
            current = torch.cuda.current_stream(device)
            if self._last_collective_event is not None:
                current.wait_event(self._last_collective_event)

            ready = torch.cuda.Event()
            done = torch.cuda.Event()
            ready.record(current)
            comm_stream = self._get_comm_stream()
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ready)
                result = runtime.all_reduce_mhc_post(
                    inp,
                    residual,
                    post,
                    comb,
                    out=out,
                )
                done.record(comm_stream)
            current.wait_event(done)
            self._remember_event(done)
            return result

    @contextmanager
    def nccl_fallback_ordering(self, device: torch.device):
        """Fence eager NCCL fallbacks into the same order as B12X AR."""

        if torch.cuda.is_current_stream_capturing():
            yield
            return

        with self._collective_lock:
            current = torch.cuda.current_stream(device)
            if self._last_collective_event is not None:
                current.wait_event(self._last_collective_event)
            yield
            done = torch.cuda.Event()
            done.record(current)
            self._remember_event(done)

    # ------------------------------------------------------------------
    # Buffer-pool helpers
    # ------------------------------------------------------------------

    def get_output(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        *,
        allow_alloc: bool,
    ) -> Optional[torch.Tensor]:
        """Return a cached output buffer for ``(shape, dtype)``.

        If no buffer exists and ``allow_alloc`` is False (we're inside graph
        capture) returns ``None`` so the caller falls through to NCCL.  If
        ``allow_alloc`` is True we lazily allocate one and add it to the pool.
        """
        key = (tuple(shape), dtype)
        with self._lock:
            cached = self._out_pool.get(key)
            if cached is not None:
                return cached
            if not allow_alloc:
                return None
            out = torch.empty(shape, dtype=dtype, device=self.runtime.device)
            self._out_pool[key] = out
            return out

    def get_eager_output(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        *,
        allow_alloc: bool,
    ) -> Optional[torch.Tensor]:
        key = (tuple(shape), dtype)
        with self._lock:
            cached = self._eager_out_pool.get(key)
            if cached is not None:
                slot = self._eager_out_next_slot.get(key, 0)
                self._eager_out_next_slot[key] = (slot + 1) % len(cached)
                return cached[slot]
            if not allow_alloc:
                return None
            outputs = tuple(
                torch.empty(shape, dtype=dtype, device=self.runtime.device)
                for _ in range(_EAGER_OUTPUT_SLOTS)
            )
            self._eager_out_pool[key] = outputs
            self._eager_out_next_slot[key] = 1 % len(outputs)
            return outputs[0]

    def has_output(self, shape: Tuple[int, ...], dtype: torch.dtype) -> bool:
        return (tuple(shape), dtype) in self._out_pool

    def get_mhc_output(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        *,
        allow_alloc: bool,
    ) -> Optional[torch.Tensor]:
        key = (tuple(shape), dtype)
        with self._lock:
            cached = self._mhc_out_pool.get(key)
            if cached is not None:
                slot = self._mhc_out_next_slot.get(key, 0)
                self._mhc_out_next_slot[key] = (slot + 1) % len(cached)
                return cached[slot]
            if not allow_alloc:
                return None
            outputs = (
                torch.empty(shape, dtype=dtype, device=self.runtime.device),
                torch.empty(shape, dtype=dtype, device=self.runtime.device),
            )
            self._mhc_out_pool[key] = outputs
            self._mhc_out_next_slot[key] = 1
            return outputs[0]

    def get_eager_mhc_output(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        *,
        allow_alloc: bool,
    ) -> Optional[torch.Tensor]:
        key = (tuple(shape), dtype)
        with self._lock:
            cached = self._eager_mhc_out_pool.get(key)
            if cached is not None:
                slot = self._eager_mhc_out_next_slot.get(key, 0)
                self._eager_mhc_out_next_slot[key] = (slot + 1) % len(cached)
                return cached[slot]
            if not allow_alloc:
                return None
            outputs = tuple(
                torch.empty(shape, dtype=dtype, device=self.runtime.device)
                for _ in range(_EAGER_OUTPUT_SLOTS)
            )
            self._eager_mhc_out_pool[key] = outputs
            self._eager_mhc_out_next_slot[key] = 1 % len(outputs)
            return outputs[0]

    # ------------------------------------------------------------------
    # Warmup: drain IPC + JIT + per-shape pool allocations BEFORE capture
    # ------------------------------------------------------------------

    def warmup(self, shapes: Iterable[Tuple[int, int]], dtype: torch.dtype = torch.bfloat16) -> None:
        """Pre-init IPC handles and pre-allocate output buffers for every
        shape we may see during graph capture.

        For each shape we:
            1. Allocate a persistent input tensor (kept alive in
               ``self._warmup_inputs``).
            2. Allocate an output tensor in the pool.
            3. Run ``runtime.all_reduce`` once outside graph capture to JIT
               the kernel and ensure dbuf peer-pointer machinery is wired up.
            4. Synchronise the device so any deferred init in the kernel /
               extension is fully drained before capture starts.

        This is idempotent — re-running with the same shapes is a no-op.
        """
        device = self.runtime.device
        for t, h in shapes:
            key = ((t, h), dtype)
            with self._lock:
                if key in self._warmup_done:
                    continue
            shape = (t, h)
            # 1. Persistent input tensor (kept alive on the bundle).
            inp = torch.zeros(shape, dtype=dtype, device=device)
            # 2. Persistent output tensor in the pool.
            out = torch.empty(shape, dtype=dtype, device=device)
            with self._lock:
                self._warmup_inputs[key] = inp
                self._out_pool[key] = out
            # 3. Drive the kernel once (eager, NOT under capture).  This
            #    triggers extension JIT, dbuf slot init, kernel dispatch warm
            #    on the current stream.  We deliberately ignore numerical
            #    correctness — we only need the side-effects.
            try:
                if self.runtime.should_allreduce(inp):
                    self.runtime.all_reduce(inp, out=out)
            except Exception as exc:  # noqa: BLE001
                # If warmup itself fails we still register the shape as
                # "tried" so we don't loop, but we surface a warning.  The
                # patch will fall through to NCCL for this shape.
                logger.warning(
                    "[b12x AR] warmup failed for shape=%s dtype=%s: %s",
                    shape,
                    dtype,
                    exc,
                )
            with self._lock:
                self._warmup_done.add(key)
        # 4. Final sync: ensure every async init is committed before the
        #    caller starts a graph capture on this device.
        torch.cuda.synchronize(device=device)

    def warmup_eager(
        self,
        shapes: Iterable[Tuple[int, int]],
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Pre-create the eager runtime and output rings outside capture.

        Eager serving calls can overlap with graph replay.  They therefore use
        a separate PCIe AR runtime and separate output storage from captured
        graphs, but still get the same no-JIT/no-IPC hot path before traffic.
        """

        runtime = self.ensure_eager_runtime()
        device = runtime.device
        for t, h in shapes:
            key = ((t, h), dtype)
            with self._lock:
                if key in self._eager_warmup_done:
                    continue
            shape = (t, h)
            inp = torch.zeros(shape, dtype=dtype, device=device)
            out = self.get_eager_output(shape, dtype, allow_alloc=True)
            try:
                if runtime.should_allreduce(inp):
                    runtime.all_reduce(inp, out=out)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[b12x AR] eager warmup failed for shape=%s dtype=%s: %s",
                    shape,
                    dtype,
                    exc,
                )
            with self._lock:
                self._eager_warmup_done.add(key)
        torch.cuda.synchronize(device=device)

    def warmup_mhc_post(
        self,
        shapes: Iterable[Tuple[int, int]],
        *,
        hc: int = 4,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        device = self.runtime.device
        for t, h in shapes:
            if not _is_fast_shape((t, h), torch.tensor([], dtype=dtype).element_size()):
                continue
            out_shape = (t, hc, h)
            x = torch.zeros((t, h), dtype=dtype, device=device)
            residual = torch.zeros(out_shape, dtype=dtype, device=device)
            post = torch.zeros((t, hc), dtype=torch.float32, device=device)
            comb = torch.zeros((t, hc, hc), dtype=torch.float32, device=device)
            outputs = (
                torch.empty(out_shape, dtype=dtype, device=device),
                torch.empty(out_shape, dtype=dtype, device=device),
            )
            with self._lock:
                self._mhc_out_pool[(out_shape, dtype)] = outputs
                self._mhc_out_next_slot[(out_shape, dtype)] = 0
            try:
                for out in outputs:
                    self.runtime.all_reduce_mhc_post(x, residual, post, comb, out=out)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[b12x AR] fused MHC-post warmup failed for shape=%s hc=%s dtype=%s: %s",
                    (t, h),
                    hc,
                    dtype,
                    exc,
                )
        torch.cuda.synchronize(device=device)

    def close(self) -> None:
        for runtime in (self.runtime, self._eager_runtime):
            if runtime is None:
                continue
            try:
                runtime.close()
            except Exception:  # noqa: BLE001
                pass


def _runtime_key(group: ProcessGroup, device: torch.device) -> Tuple[int, int, int]:
    """Stable key — id() of the group object plus the device index."""
    import torch.distributed as dist

    world_size = dist.get_world_size(group=group)
    device_index = device.index if device.index is not None else 0
    return (id(group), world_size, device_index)


def _get_or_create_exchange_group(
    group: ProcessGroup, *, allow_create: bool
) -> Optional[ProcessGroup]:
    """Return a B12X-private CPU exchange group for graph metadata collectives.

    SGLang uses ``GroupCoordinator.cpu_group`` for in-capture barriers.  B12X
    also needs CPU collectives to exchange IPC metadata after graph capture.
    Reusing SGLang's group can mis-order those collectives when one rank exits
    the graph-capture context while peers are still at an in-capture barrier.
    A private Gloo group keeps B12X metadata exchange independent from SGLang's
    graph-capture synchronization order.
    """

    import torch.distributed as dist

    key = id(group)
    exchange_group = _EXCHANGE_GROUPS.get(key)
    if exchange_group is not None:
        return exchange_group
    if not allow_create:
        return None

    with _RUNTIME_LOCK:
        exchange_group = _EXCHANGE_GROUPS.get(key)
        if exchange_group is not None:
            return exchange_group

        if hasattr(dist, "get_process_group_ranks"):
            ranks = list(dist.get_process_group_ranks(group))
        else:
            ranks = list(range(dist.get_world_size(group=group)))
        backend = "gloo"
        try:
            exchange_group = dist.new_group(ranks=ranks, backend=backend)
        except TypeError:
            exchange_group = dist.new_group(ranks=ranks)
        _EXCHANGE_GROUPS[key] = exchange_group
        if _verbose():
            logger.info(
                "[b12x AR] created private exchange group (world_size=%d ranks=%s backend=%s)",
                dist.get_world_size(group=exchange_group),
                ranks,
                backend,
            )
        return exchange_group


def _create_pcie_runtime(
    exchange_group: ProcessGroup,
    device: torch.device,
) -> PCIeOneshotAllReduce:
    return PCIeOneshotAllReduce.from_exchange_group(
        exchange_group=exchange_group,
        device=device,
        eager_buffer_bytes=_DEFAULT_EAGER_BYTES,
        max_size=_DEFAULT_EAGER_BYTES,
        end_barrier=_end_barrier_enabled(),
    )


def _get_or_create_runtime(
    group: ProcessGroup, device: torch.device, *, allow_create: bool = True
) -> Optional[_RuntimeBundle]:
    import torch.distributed as dist

    world_size = dist.get_world_size(group=group)
    if world_size not in SUPPORTED_WORLD_SIZES:
        if _verbose():
            logger.warning(
                "[b12x AR] world size %d not supported by PCIe oneshot; falling through",
                world_size,
            )
        return None

    exchange_group = _get_or_create_exchange_group(group, allow_create=allow_create)
    if exchange_group is None:
        return None

    key = _runtime_key(exchange_group, device)
    bundle = _RUNTIMES.get(key)
    if bundle is not None:
        return bundle
    if not allow_create:
        return None

    # Construction MUST NOT run under cuda graph capture: it does IPC handle
    # exchange (NCCL CPU broadcast) and ``cudaMalloc``s.  Refuse to construct
    # if the current stream is capturing — caller should pre-warm via the
    # graph_capture wrapper instead.
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        if _verbose():
            logger.warning(
                "[b12x AR] refusing to construct runtime under stream capture; "
                "falling through to NCCL"
            )
        return None

    with _RUNTIME_LOCK:
        bundle = _RUNTIMES.get(key)
        if bundle is not None:
            return bundle
        try:
            runtime = _create_pcie_runtime(exchange_group, device)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[b12x AR] failed to initialise PCIe oneshot runtime (world_size=%d, device=%s): %s",
                world_size,
                device,
                exc,
            )
            return None
        bundle = _RuntimeBundle(runtime)
        _RUNTIMES[key] = bundle
        if _verbose():
            logger.info(
                "[b12x AR] PCIe oneshot runtime ready (world_size=%d, device=%s)",
                world_size,
                device,
            )
        return bundle


def _get_existing_runtime_for_coordinator(group_coordinator: Any) -> Optional[_RuntimeBundle]:
    exchange_group = getattr(group_coordinator, "cpu_group", None)
    if exchange_group is None:
        exchange_group = getattr(group_coordinator, "device_group", None)
    device = getattr(group_coordinator, "device", None)
    if (
        exchange_group is None
        or device is None
        or not isinstance(device, torch.device)
        or device.type != "cuda"
    ):
        return None
    return _get_or_create_runtime(exchange_group, device, allow_create=False)


# ---------------------------------------------------------------------------
# Fast-path predicate
# ---------------------------------------------------------------------------


def _is_fast_path(inp: torch.Tensor) -> bool:
    return _fast_path_reject_reason(inp) is None


def _fast_path_reject_reason(inp: torch.Tensor) -> Optional[str]:
    if inp.dtype != torch.bfloat16:
        return "dtype"
    if inp.device.type != "cuda":
        return "device"
    if not inp.is_contiguous():
        return "noncontiguous"
    shape = tuple(inp.shape)
    if len(shape) < 1:
        return "rank0"
    last = shape[-1]
    if last not in _DSV4_HIDDENS_FAST_PATH:
        return f"hidden_{last}"
    rows = 1
    for dim in shape[:-1]:
        rows *= int(dim)
    if rows == 0:
        return "zero_rows"
    if rows > _max_tokens():
        return f"rows_gt_{_max_tokens()}"
    if rows * last * inp.element_size() > _DEFAULT_EAGER_BYTES:
        return "bytes_gt_eager"
    return None


# ---------------------------------------------------------------------------
# Allreduce dispatch helper
# ---------------------------------------------------------------------------


def _b12x_all_reduce(group_coordinator: Any, input_: torch.Tensor) -> Optional[torch.Tensor]:
    """Run b12x oneshot AR if eligible; return ``None`` on fall-through."""

    capturing = torch.cuda.is_current_stream_capturing() if torch.cuda.is_available() else False
    if group_coordinator.world_size == 1:
        _record_trace("world_size_1", input_, capturing=capturing)
        return input_
    reject_reason = _fast_path_reject_reason(input_)
    if reject_reason is not None:
        _record_trace(f"reject_{reject_reason}", input_, capturing=capturing)
        return None

    if _graph_disabled() and capturing:
        _record_trace("reject_graph_disabled", input_, capturing=capturing)
        return None

    # IPC handle exchange uses ``broadcast_object_list(..., device="cpu")`` so
    # we MUST pass the Gloo CPU group; the NCCL device_group has no CPU backend
    # and triggers ``No backend type associated with device type cpu``.
    exchange_group = getattr(group_coordinator, "cpu_group", None)
    if exchange_group is None:
        exchange_group = getattr(group_coordinator, "device_group", None)
    if exchange_group is None:
        _record_trace("reject_no_exchange_group", input_, capturing=capturing)
        return None
    device = getattr(group_coordinator, "device", None)
    if device is None or not isinstance(device, torch.device) or device.type != "cuda":
        _record_trace("reject_bad_device", input_, capturing=capturing)
        return None

    # Construction is NOT permitted while a stream is being captured.  If we
    # haven't seen this group/device before AND we're inside capture, fall
    # through — the prewarm path should have been called earlier.
    bundle = _get_or_create_runtime(exchange_group, device, allow_create=not capturing)
    if bundle is None:
        _record_trace("reject_no_runtime", input_, capturing=capturing)
        return None

    try:
        runtime = bundle.runtime if capturing else bundle.ensure_eager_runtime()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[b12x AR] failed to initialise eager PCIe oneshot runtime "
            "(shape=%s, dtype=%s): %s",
            tuple(input_.shape),
            input_.dtype,
            exc,
        )
        _record_trace("reject_no_runtime", input_, capturing=capturing)
        return None
    if not runtime.should_allreduce(input_):
        _record_trace("reject_runtime_should_false", input_, capturing=capturing)
        return None

    # Output buffer: must come from the pre-allocated pool when capturing.
    if capturing:
        out = bundle.get_output(tuple(input_.shape), input_.dtype, allow_alloc=False)
    else:
        out = bundle.get_eager_output(tuple(input_.shape), input_.dtype, allow_alloc=True)
    if out is None:
        # Capture-time fall-through: shape was not pre-warmed.  Logging this
        # at WARN once per (capture, shape) would be ideal but we keep it
        # cheap and let the warning fire on every uncaptured warmup miss.
        if _verbose():
            logger.warning(
                "[b12x AR] output buffer for shape=%s dtype=%s missing during "
                "capture; falling through to NCCL",
                tuple(input_.shape),
                input_.dtype,
            )
        _record_trace("reject_missing_capture_output", input_, capturing=capturing)
        return None

    try:
        bundle.run_all_reduce_ordered(input_, out)
    except Exception as exc:  # noqa: BLE001
        # Surface the first failure loudly but continue via fall-through.
        logger.warning(
            "[b12x AR] PCIe oneshot allreduce failed (shape=%s, dtype=%s): %s — falling back to NCCL",
            tuple(input_.shape),
            input_.dtype,
            exc,
        )
        _record_trace("reject_runtime_exception", input_, capturing=capturing)
        return None
    _record_trace("hit", input_, capturing=capturing)
    return out


def b12x_all_reduce_mhc_post(
    input_: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    *,
    group_coordinator: Any = None,
) -> Optional[torch.Tensor]:
    """Try the DSv4 fused TP allreduce + MHC-post fast path.

    Returns ``None`` when the shape/runtime is not eligible so the caller can
    fall back to the normal allreduce followed by TileLang ``mhc_post``.
    """

    if not (_enabled() and _fused_mhc_post_enabled()):
        return None
    if not _is_fast_path(input_):
        return None
    if residual.dtype != torch.bfloat16 or residual.ndim != 3:
        return None
    if residual.shape[0] != input_.shape[0] or residual.shape[2] != input_.shape[1]:
        return None
    if post.ndim == 3 and post.shape[-1] == 1:
        post = post.squeeze(-1)
    if post.dtype != torch.float32 or post.shape != residual.shape[:2]:
        return None
    if comb.dtype != torch.float32 or comb.shape != (
        residual.shape[0],
        residual.shape[1],
        residual.shape[1],
    ):
        return None
    if not (
        input_.is_contiguous()
        and residual.is_contiguous()
        and post.is_contiguous()
        and comb.is_contiguous()
    ):
        return None

    if group_coordinator is None:
        try:
            from sglang.srt.distributed import parallel_state as ps

            group_coordinator = ps.get_tp_group()
        except Exception:  # noqa: BLE001
            return None
    if group_coordinator.world_size == 1:
        return None

    capturing = torch.cuda.is_current_stream_capturing() if torch.cuda.is_available() else False
    if _graph_disabled() and capturing:
        return None

    exchange_group = getattr(group_coordinator, "cpu_group", None)
    if exchange_group is None:
        exchange_group = getattr(group_coordinator, "device_group", None)
    device = getattr(group_coordinator, "device", None)
    if exchange_group is None or device is None or device.type != "cuda":
        return None

    bundle = _get_or_create_runtime(exchange_group, device, allow_create=not capturing)
    if bundle is None or not bundle.runtime.should_allreduce(input_):
        return None
    try:
        runtime = bundle.runtime if capturing else bundle.ensure_eager_runtime()
    except Exception:  # noqa: BLE001
        return None
    if not runtime.should_allreduce(input_):
        return None

    out_shape = tuple(residual.shape)
    if capturing:
        out = bundle.get_mhc_output(out_shape, residual.dtype, allow_alloc=False)
    else:
        out = bundle.get_eager_mhc_output(out_shape, residual.dtype, allow_alloc=True)
    if out is None:
        if _verbose():
            logger.warning(
                "[b12x AR] fused MHC-post output buffer missing during capture; "
                "falling back to unfused path for shape=%s",
                out_shape,
            )
        return None

    try:
        return bundle.run_mhc_post_ordered(
            input_,
            residual,
            post,
            comb,
            out=out,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[b12x AR] fused allreduce+MHC-post failed (x=%s residual=%s): %s",
            tuple(input_.shape),
            tuple(residual.shape),
            exc,
        )
        return None


# ---------------------------------------------------------------------------
# Graph-capture wrapper: register IPC handles after each capture
# ---------------------------------------------------------------------------


def _make_graph_capture_wrapper(original_graph_capture):
    """Wrap ``GroupCoordinator.graph_capture`` so we

    1. construct the b12x runtime up-front (out of capture),
    2. pre-warm it for every shape we expect inside capture, and
    3. register graph buffers post-capture so replays can resolve peer ptrs.
    """

    @contextmanager
    def graph_capture_wrapper(self, *args, **kwargs):
        # PCIe oneshot's IPC-handle exchange needs a Gloo CPU group;
        # ``self.device_group`` is NCCL-only.
        exchange_group = getattr(self, "cpu_group", None) or getattr(self, "device_group", None)
        device = getattr(self, "device", None)
        bundle: Optional[_RuntimeBundle] = None

        if (
            exchange_group is not None
            and isinstance(device, torch.device)
            and device.type == "cuda"
            and not _graph_disabled()
        ):
            try:
                bundle = _get_or_create_runtime(exchange_group, device, allow_create=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[b12x AR] runtime construction inside graph_capture wrapper failed: %s",
                    exc,
                )
                bundle = None

            if bundle is not None:
                shapes = _capture_prewarm_shapes(os.environ.get(_ENV_PREWARM))
                try:
                    bundle.warmup(shapes, dtype=torch.bfloat16)
                    bundle.warmup_eager(shapes, dtype=torch.bfloat16)
                    if _fused_mhc_post_enabled():
                        bundle.warmup_mhc_post(
                            shapes,
                            hc=_fused_mhc_hc(),
                            dtype=torch.bfloat16,
                        )
                    if _verbose():
                        logger.info(
                            "[b12x AR] pre-warmed %d shape(s) before graph capture: %s",
                            len(shapes),
                            shapes,
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "[b12x AR] warmup before graph capture failed: %s — capture "
                        "will fall through to NCCL for affected shapes",
                        exc,
                    )

        with original_graph_capture(self, *args, **kwargs) as ctx:
            yield ctx

        # Register only after the SGLang capture context exits cleanly.  Do
        # not run distributed metadata exchange from the yield/finally path:
        # if one rank unwinds early while peers are still inside SGLang's
        # in-capture barriers, the B12X collective can mask the real failure
        # as a rank-coordination deadlock.
        if bundle is not None:
            try:
                bundle.runtime.register_graph_buffers()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[b12x AR] register_graph_buffers failed: %s",
                    exc,
                )

    return graph_capture_wrapper


# ---------------------------------------------------------------------------
# Top-level patch entry point
# ---------------------------------------------------------------------------


def apply_dsv4_allreduce_patch(force: bool = False) -> bool:
    """Install the monkey-patch.  Returns True if the patch was applied (or
    was already applied).

    v2 also installs a graph_capture wrapper that pre-warms IPC handles and
    output buffers for every shape in ``B12X_PCIE_AR_PREWARM_SHAPES`` (default
    ``"1,4096;4,4096;5,4096"``) before sglang starts capturing.  Without this
    pre-warm the kernel's first invocation under capture allocates IPC peers
    on the fly and triggers ``cudaErrorStreamCaptureInvalidated``.
    """

    global _PATCH_APPLIED
    if not force and not _enabled():
        if _verbose():
            logger.info(
                "[b12x AR] %s not set; skipping patch install",
                _ENV_ENABLE,
            )
        return False

    with _PATCH_LOCK:
        if _PATCH_APPLIED:
            return True

        try:
            from sglang.srt.distributed import communication_op as comm_op
            from sglang.srt.distributed import parallel_state as ps
        except Exception as exc:  # noqa: BLE001
            logger.warning("[b12x AR] sglang not importable: %s", exc)
            return False

        original_tmp_ar = comm_op.tensor_model_parallel_all_reduce
        original_group_all_reduce = ps.GroupCoordinator.all_reduce
        original_graph_capture = ps.GroupCoordinator.graph_capture

        def patched_tmp_ar(input_: torch.Tensor) -> torch.Tensor:
            group = ps.get_tp_group()
            result = _b12x_all_reduce(group, input_)
            if result is not None:
                return result
            bundle = _get_existing_runtime_for_coordinator(group)
            if bundle is not None and input_.device.type == "cuda":
                with bundle.nccl_fallback_ordering(input_.device):
                    return original_tmp_ar(input_)
            return original_tmp_ar(input_)

        def patched_group_all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
            result = _b12x_all_reduce(self, input_)
            if result is not None:
                return result
            bundle = _get_existing_runtime_for_coordinator(self)
            if bundle is not None and input_.device.type == "cuda":
                with bundle.nccl_fallback_ordering(input_.device):
                    return original_group_all_reduce(self, input_)
            return original_group_all_reduce(self, input_)

        comm_op.tensor_model_parallel_all_reduce = patched_tmp_ar
        ps.GroupCoordinator.all_reduce = patched_group_all_reduce
        ps.GroupCoordinator.graph_capture = _make_graph_capture_wrapper(original_graph_capture)

        # Stash originals on the modules so unpatch (if needed) can restore.
        comm_op._b12x_original_tmp_ar = original_tmp_ar
        ps.GroupCoordinator._b12x_original_all_reduce = original_group_all_reduce
        ps.GroupCoordinator._b12x_original_graph_capture = original_graph_capture

        _PATCH_APPLIED = True
        if _verbose():
            logger.info("[b12x AR] PCIe oneshot allreduce patch installed")
        return True


def is_patch_applied() -> bool:
    return _PATCH_APPLIED


def reset_runtime_cache() -> None:
    """Drop cached runtimes — primarily for tests."""
    with _RUNTIME_LOCK:
        for bundle in list(_RUNTIMES.values()):
            bundle.close()
        _RUNTIMES.clear()


__all__ = [
    "apply_dsv4_allreduce_patch",
    "b12x_all_reduce_mhc_post",
    "is_patch_applied",
    "reset_runtime_cache",
]
