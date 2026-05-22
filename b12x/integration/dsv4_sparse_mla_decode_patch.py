"""Monkey-patch ``flash_mla.flash_mla_with_kvcache`` to dispatch DSv4 sparse
MLA calls to the b12x CuTe DSL kernel.

Activated by setting ``B12X_MLA_DSV4_CUTE=1`` in the environment.  The legacy
``B12X_MLA_DECODE_CUTE=1`` name is kept as an alias for existing launchers.
When activated, ``apply_dsv4_sparse_mla_decode_patch()`` replaces
``flash_mla.flash_mla_interface.flash_mla_with_kvcache`` with a wrapper that
intercepts the DSv4 sparse MLA contract (FP8 KV cache, indices supplied,
H_Q=64 / H_Q=16 head budgets) and routes to
:func:`b12x.cute.sm120.sparse_mla_decode_dsv4.run_dsv4_sparse_mla_decode`.

All other shapes/dtypes fall through to the upstream / V1-patched
implementation.

Important: this integration hook is intentionally gated OFF by default.  The
DSv4 oracle supports the live main tier, extra tier, and attention sink
semantics, but the CuTe kernel body must accept the page-major MODEL1 layout
before this can be used as a production fast path.

Mirror of Track A's prewarm-before-graph-capture pattern: see
``b12x/integration/dsv4_allreduce_patch.py`` for the proven recipe.
"""

from __future__ import annotations

import fcntl
import logging
import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration knobs
# ---------------------------------------------------------------------------
_ENV_ENABLE_PRIMARY = "B12X_MLA_DSV4_CUTE"
_ENV_ENABLE = "B12X_MLA_DECODE_CUTE"
_ENV_PREFILL_ROWS4_UNION = "B12X_MLA_DSV4_PREFILL_ROWS4_UNION"
_ENV_PREFILL_ROWS4_DIRECT = "B12X_MLA_DSV4_PREFILL_ROWS4_DIRECT"
_ENV_PREFILL_MULTIQ4_UNION = "B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION"
_ENV_DRYRUN = "B12X_MLA_DECODE_CUTE_DRYRUN"
_ENV_DRYRUN_MAX_LOGS = "B12X_MLA_DECODE_CUTE_DRYRUN_MAX_LOGS"
_ENV_ANALYZE_INDICES = "B12X_MLA_DSV4_ANALYZE_INDICES"
_ENV_ANALYZE_ROWS = "B12X_MLA_DSV4_ANALYZE_ROWS"
_ENV_ALLOW_EXTRA = "B12X_MLA_DECODE_CUTE_ALLOW_EXTRA"
_ENV_MIN_ROWS = "B12X_MLA_DSV4_CUTE_MIN_ROWS"
_ENV_MAX_ROWS = "B12X_MLA_DSV4_CUTE_MAX_ROWS"
_ENV_PREWARM = "B12X_MLA_DECODE_CUTE_PREWARM"
_ENV_PREWARM_MAIN_PAGES = "B12X_MLA_DECODE_CUTE_PREWARM_MAIN_PAGES"
_ENV_PREWARM_EXTRA_PAGES = "B12X_MLA_DECODE_CUTE_PREWARM_EXTRA_PAGES"
_ENV_PREWARM_ROWS = "B12X_MLA_DECODE_CUTE_PREWARM_ROWS"
_ENV_PREWARM_HEADS = "B12X_MLA_DECODE_CUTE_PREWARM_HEADS"
_ENV_PREWARM_LOCK_PATH = "B12X_MLA_DECODE_CUTE_PREWARM_LOCK_PATH"
_ENV_PREFILL_PREWARM_ROWS = "B12X_MLA_DSV4_PREFILL_PREWARM_ROWS"
_ENV_PREFILL_PREWARM_HEADS = "B12X_MLA_DSV4_PREFILL_PREWARM_HEADS"
_ENV_PREFILL_ROWS4_BUCKETS = "B12X_MLA_DSV4_PREFILL_ROWS4_BUCKETS"
_ENV_VERBOSE_PRIMARY = "B12X_MLA_DSV4_CUTE_VERBOSE"
_ENV_VERBOSE = "B12X_MLA_DECODE_CUTE_VERBOSE"
_ENV_KERNEL_ENABLE = "B12X_MLA_DSV4_ENABLE_KERNEL"
_ENV_ROUTE_TIMING = "B12X_MLA_DSV4_ROUTE_TIMING"
_ENV_CUDA_GRAPH_BS = "CUDA_GRAPH_BS"
_ENV_CUDA_GRAPH_MAX_BS = "CUDA_GRAPH_MAX_BS"
_ENV_MAX_RUNNING_REQUESTS = "MAX_RUNNING_REQUESTS"
_ENV_SPECULATIVE_NUM_DRAFT_TOKENS = "SPECULATIVE_NUM_DRAFT_TOKENS"
_ENV_SPECULATIVE_NUM_STEPS = "SPECULATIVE_NUM_STEPS"
_ENV_ENABLE_SPECULATIVE = "ENABLE_SPECULATIVE"

_DSV4_NOPE_DIM = 448
_DSV4_ROPE_DIM = 64
_DSV4_HEAD_DIM = _DSV4_NOPE_DIM + _DSV4_ROPE_DIM   # 512
_DSV4_V_HEAD_DIM = 512
_DSV4_PACKED_BYTES = 584

# Module-level latches so the patch is idempotent.
_PATCH_LOCK = threading.Lock()
_PATCH_APPLIED = False
_DRYRUN_LOG_COUNT = 0
_DRYRUN_LOG_LOCK = threading.Lock()
_ANALYZE_LOGGED = False
_ANALYZE_LOG_LOCK = threading.Lock()
_PREWARM_LOCK = threading.Lock()
_PREWARMED_DEVICE_INDICES: set[int] = set()
_GRAPH_CAPTURE_HOOKED = False
_PATCH_CALLS = 0
_PATCH_ELIGIBLE_CALLS = 0
_PATCH_ROWS4_PREFILL_HITS = 0
_PATCH_DECODE_HITS = 0
_PATCH_FALLBACK_CALLS = 0
_PATCH_DRYRUN_FALLBACKS = 0
_PATCH_ROUTE_COUNTS: dict[
    tuple[
        str,
        str,
        tuple[int, ...],
        str,
        tuple[int, ...],
        str,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        bool,
    ],
    int,
] = {}
_PATCH_ROUTE_TIMING_NS: dict[str, int] = {}
_PATCH_ROUTE_TIMING_CALLS: dict[str, int] = {}
_ROWS4_PREFILL_WORKSPACES: dict[
    tuple[int | None, str, int, int, int], "_Rows4PrefillWorkspace"
] = {}
_ROWS4_PREFILL_WORKSPACE_LOCK = threading.Lock()
_PATCH_ROWS4_PREFILL_WORKSPACE_ALLOCS = 0
_PATCH_ROWS4_PREFILL_CAPTURE_MISSES = 0

_ROWS4 = 4
_ROWS4_PREFILL_HEADS = 64
_ROWS4_PREFILL_MAIN_WIDTH = 128
_ROWS4_PREFILL_MAX_EXTRA_WIDTH = 512
_LN2 = 0.6931471805599453


def _enabled() -> bool:
    return (
        _decode_enabled()
        or _prefill_rows4_union_enabled()
        or _prefill_rows4_direct_enabled()
    )


def _decode_enabled() -> bool:
    return (
        os.environ.get(_ENV_ENABLE_PRIMARY, "0") in ("1", "true", "yes", "on")
        or os.environ.get(_ENV_ENABLE, "0") in ("1", "true", "yes", "on")
    )


def _prefill_rows4_union_enabled() -> bool:
    return os.environ.get(_ENV_PREFILL_ROWS4_UNION, "0") in ("1", "true", "yes", "on")


def _prefill_rows4_direct_enabled() -> bool:
    return os.environ.get(_ENV_PREFILL_ROWS4_DIRECT, "0") in ("1", "true", "yes", "on")


def _prefill_rows4_dispatch_enabled() -> bool:
    return _prefill_rows4_union_enabled() or _prefill_rows4_direct_enabled()


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _prepare_prefill_rows4_union_runtime() -> None:
    """Normalize the internal rows4 kernel switch for the public integration flag."""

    if not (_prefill_rows4_union_enabled() or _prefill_rows4_direct_enabled()):
        return
    raw = os.environ.get(_ENV_PREFILL_MULTIQ4_UNION)
    if raw is None or raw.strip() == "":
        os.environ[_ENV_PREFILL_MULTIQ4_UNION] = "1"
        return
    if not _truthy_env(_ENV_PREFILL_MULTIQ4_UNION):
        raise ValueError(
            f"{_ENV_PREFILL_ROWS4_UNION}=1 or {_ENV_PREFILL_ROWS4_DIRECT}=1 "
            f"requires {_ENV_PREFILL_MULTIQ4_UNION}=1; "
            f"unset {_ENV_PREFILL_MULTIQ4_UNION} or set it to 1."
        )


def _verbose() -> bool:
    return (
        os.environ.get(_ENV_VERBOSE_PRIMARY, "0") in ("1", "true", "yes", "on")
        or os.environ.get(_ENV_VERBOSE, "0") in ("1", "true", "yes", "on")
    )


def _dryrun() -> bool:
    return os.environ.get(_ENV_DRYRUN, "0") in ("1", "true", "yes", "on")


def _route_timing_enabled() -> bool:
    return os.environ.get(_ENV_ROUTE_TIMING, "0") in ("1", "true", "yes", "on")


def _dryrun_max_logs() -> int:
    try:
        return max(0, int(os.environ.get(_ENV_DRYRUN_MAX_LOGS, "32")))
    except ValueError:
        return 32


def _analyze_indices_enabled() -> bool:
    return os.environ.get(_ENV_ANALYZE_INDICES, "0") in ("1", "true", "yes", "on")


def _analyze_rows() -> int:
    raw = os.environ.get(_ENV_ANALYZE_ROWS, "256")
    try:
        return max(2, int(raw))
    except ValueError:
        return 256


def _prewarm_enabled() -> bool:
    raw = os.environ.get(_ENV_PREWARM)
    if raw is None:
        # C64+ serving should use graph-bucket capture to warm the exact
        # buckets it will replay. The legacy broad prewarm is still the C32
        # default, where it is already validated and materially shorter.
        return _cuda_graph_max_bs_default() <= 32
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _is_launch_server_parent_process() -> bool:
    """Return True in the top-level API/server launcher process.

    The b12x MLA prewarm is useful only in scheduler workers that will capture
    CUDA graphs. Running it in the parent process performs GPU JIT work before
    SGLang forks workers and can stall boot while warming kernels that will not
    be replayed by that process.
    """

    if os.getpid() == 1:
        return True
    argv = " ".join(str(arg) for arg in sys.argv)
    return "sglang.launch_server" in argv or "launch_server.py" in argv


def _allow_extra_tier() -> bool:
    return os.environ.get(_ENV_ALLOW_EXTRA, "0") in ("1", "true", "yes", "on")


def _max_rows() -> int:
    raw = os.environ.get(_ENV_MAX_ROWS, "65536")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{_ENV_MAX_ROWS} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{_ENV_MAX_ROWS} must be positive, got {value}")
    return value


def _min_rows() -> int:
    raw = os.environ.get(_ENV_MIN_ROWS, "1")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{_ENV_MIN_ROWS} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{_ENV_MIN_ROWS} must be positive, got {value}")
    return value


def _parse_positive_int_list(
    env_name: str,
    default: str,
    *,
    max_value: int | None = None,
) -> tuple[int, ...]:
    raw = os.environ.get(env_name, default)
    values: list[int] = []
    for item in raw.replace(";", " ").replace(",", " ").split():
        item = item.strip()
        if not item:
            continue
        try:
            value = int(item)
        except ValueError as exc:
            raise ValueError(f"{env_name} contains non-integer value {item!r}") from exc
        if value <= 0:
            raise ValueError(f"{env_name} values must be positive, got {value}")
        if max_value is not None and value > max_value:
            raise ValueError(f"{env_name} values must be <= {max_value}, got {value}")
        values.append(value)
    return tuple(dict.fromkeys(values))


def _env_int(env_name: str, default: int) -> int:
    raw = os.environ.get(env_name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be an integer, got {raw!r}") from exc


def _cuda_graph_max_bs_default() -> int:
    raw_graph_max = os.environ.get(_ENV_CUDA_GRAPH_MAX_BS)
    max_running = _env_int(_ENV_MAX_RUNNING_REQUESTS, 0)
    if raw_graph_max is None or raw_graph_max.strip() == "":
        return max(32, max_running)
    return _env_int(_ENV_CUDA_GRAPH_MAX_BS, 32)


def _cuda_graph_effective_max_bs() -> int:
    max_bs = _cuda_graph_max_bs_default()
    max_running = _env_int(_ENV_MAX_RUNNING_REQUESTS, 0)
    if max_running > 0:
        return min(max_bs, max_running)
    return max_bs


def _default_cuda_graph_bs() -> tuple[int, ...]:
    raw = os.environ.get(_ENV_CUDA_GRAPH_BS)
    max_bs = _cuda_graph_effective_max_bs()
    if raw is not None and raw.strip():
        values: list[int] = []
        for item in raw.replace(";", " ").replace(",", " ").split():
            item = item.strip()
            if not item:
                continue
            try:
                value = int(item)
            except ValueError as exc:
                raise ValueError(f"{_ENV_CUDA_GRAPH_BS} contains non-integer value {item!r}") from exc
            if value <= 0:
                raise ValueError(f"{_ENV_CUDA_GRAPH_BS} values must be positive, got {value}")
            if value > max_bs:
                continue
            values.append(value)
        if not values:
            values.append(max_bs)
        return tuple(dict.fromkeys(values))
    if max_bs == 64:
        return (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64)
    return tuple(range(1, max_bs + 1))


def _default_prewarm_rows() -> str:
    max_rows = _max_rows()
    draft_tokens = max(1, _env_int(_ENV_SPECULATIVE_NUM_DRAFT_TOKENS, 4))
    draft_extend_tokens = max(1, _env_int(_ENV_SPECULATIVE_NUM_STEPS, 3) + 1)
    enable_speculative = os.environ.get(_ENV_ENABLE_SPECULATIVE, "1").strip().lower()
    speculative_enabled = enable_speculative not in ("0", "false", "no", "off")
    include_decode_rows = (
        not speculative_enabled
        or os.environ.get("B12X_MLA_DSV4_ALLOW_DRAFT_DECODE", "0").strip().lower()
        in ("1", "true", "yes", "on")
    )
    include_target_verify_rows = (
        speculative_enabled
        and os.environ.get("B12X_MLA_DSV4_ALLOW_TARGET_VERIFY", "1").strip().lower()
        in ("1", "true", "yes", "on")
    )
    include_draft_extend_rows = (
        speculative_enabled
        and os.environ.get("B12X_MLA_DSV4_ALLOW_DRAFT_EXTEND", "0").strip().lower()
        in ("1", "true", "yes", "on")
    )
    rows: list[int] = []
    for bs in _default_cuda_graph_bs():
        if include_decode_rows and bs <= max_rows:
            rows.append(bs)
        verify_rows = bs * draft_tokens
        if include_target_verify_rows and verify_rows <= max_rows:
            rows.append(verify_rows)
        draft_extend_rows = bs * draft_extend_tokens
        if include_draft_extend_rows and draft_extend_rows <= max_rows:
            rows.append(draft_extend_rows)
    return ",".join(str(row) for row in dict.fromkeys(sorted(rows)))


def _prewarm_rows() -> tuple[int, ...]:
    return _parse_positive_int_list(
        _ENV_PREWARM_ROWS,
        # Main graph uses rows=bs*speculative_num_draft_tokens for EAGLE
        # verify, while draft graph uses rows=bs. Keep prewarm tied to the
        # configured graph buckets instead of warming stale exact-tail shapes.
        _default_prewarm_rows(),
        max_value=_max_rows(),
    )


def _prefill_prewarm_rows() -> tuple[int, ...]:
    raw = os.environ.get(_ENV_PREFILL_PREWARM_ROWS)
    if raw is not None and raw.strip().lower() in ("0", "false", "off", "none"):
        return ()
    max_rows = _max_rows()
    default = (
        ",".join(
            str(row)
            for row in (256, 1280, 2048, 2816, 6144, 7168, 7936, 8192)
            if row <= max_rows
        )
        if _prefill_rows4_union_enabled() or _prefill_rows4_direct_enabled()
        else ""
    )
    if raw is not None and raw.strip() == "":
        raw = default
    if raw is not None:
        values: list[int] = []
        for item in raw.replace(";", ",").split(","):
            item = item.strip()
            if not item:
                continue
            try:
                value = int(item)
            except ValueError as exc:
                raise ValueError(
                    f"{_ENV_PREFILL_PREWARM_ROWS} contains non-integer value {item!r}"
                ) from exc
            if value <= 0:
                raise ValueError(
                    f"{_ENV_PREFILL_PREWARM_ROWS} values must be positive, got {value}"
                )
            if value > max_rows:
                raise ValueError(
                    f"{_ENV_PREFILL_PREWARM_ROWS} values must be <= {max_rows}, got {value}"
                )
            values.append(value)
        return tuple(dict.fromkeys(values))
    return _parse_positive_int_list(
        _ENV_PREFILL_PREWARM_ROWS,
        default,
        max_value=max_rows,
    )


def _prefill_prewarm_heads() -> tuple[int, ...]:
    heads = _parse_positive_int_list(
        _ENV_PREFILL_PREWARM_HEADS,
        "16",
        max_value=64,
    )
    for head_count in heads:
        if head_count not in (16, 64):
            raise ValueError(
                f"{_ENV_PREFILL_PREWARM_HEADS} supports only 16 or 64 heads, "
                f"got {head_count}"
            )
    return heads


def _prefill_rows4_buckets() -> tuple[int, ...]:
    rows = list(
        _parse_positive_int_list(
            _ENV_PREFILL_ROWS4_BUCKETS,
            "",
            max_value=_max_rows(),
        )
    )
    rows.extend(_prefill_prewarm_rows())
    buckets = sorted({_ceil_rows4(row) for row in rows if row > 0})
    return tuple(buckets)


def _ceil_rows4(rows: int) -> int:
    return ((int(rows) + _ROWS4 - 1) // _ROWS4) * _ROWS4


def _rows4_bucket_for(padded_rows: int) -> int:
    for bucket in _prefill_rows4_buckets():
        if padded_rows <= bucket:
            return bucket
    return padded_rows


def _decode_prewarm_specs() -> tuple[tuple[int, int], ...]:
    specs: list[tuple[int, int]] = []
    decode_heads = _parse_positive_int_list(_ENV_PREWARM_HEADS, "64", max_value=64)
    for heads in decode_heads:
        if heads not in (16, 64):
            raise ValueError(f"{_ENV_PREWARM_HEADS} supports only 16 or 64 heads, got {heads}")
        specs.extend((rows, heads) for rows in _prewarm_rows())
    return tuple(dict.fromkeys(specs))


def _prefill_prewarm_specs() -> tuple[tuple[int, int], ...]:
    specs: list[tuple[int, int]] = []

    prefill_rows = _prefill_prewarm_rows()
    if prefill_rows:
        for heads in _prefill_prewarm_heads():
            specs.extend((rows, heads) for rows in prefill_rows)
    return tuple(dict.fromkeys(specs))


def _prewarm_specs() -> tuple[tuple[int, int], ...]:
    """Compatibility alias for the decode sparse-MLA prewarm contract.

    Rows4 prefill kernels have their own workspace and launch contract. Mixing
    their large token buckets into decode sparse-MLA prewarm compiles the wrong
    kernels on the graph-capture startup path.
    """

    return _decode_prewarm_specs()


def _prewarm_page_count(env_name: str, default: int) -> int:
    raw = os.environ.get(env_name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be an integer page count, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{env_name} must be positive, got {value}")
    return value


def _current_is_sm120() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major == 12


def _shape(tensor: Optional[torch.Tensor]) -> tuple[int, ...] | None:
    if tensor is None:
        return None
    return tuple(int(dim) for dim in tensor.shape)


def _current_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _record_patch_route(
    *,
    route: str,
    reason: str,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    extra_k_cache: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    capturing: bool,
) -> None:
    key = (
        route,
        reason,
        tuple(int(dim) for dim in q.shape),
        str(q.dtype),
        tuple(int(dim) for dim in k_cache.shape),
        str(k_cache.dtype),
        _shape(extra_k_cache),
        _shape(indices),
        _shape(topk_length),
        _shape(extra_indices),
        bool(capturing),
    )
    _PATCH_ROUTE_COUNTS[key] = _PATCH_ROUTE_COUNTS.get(key, 0) + 1


def _record_route_timing(route: str, elapsed_ns: int) -> None:
    _PATCH_ROUTE_TIMING_NS[route] = _PATCH_ROUTE_TIMING_NS.get(route, 0) + int(elapsed_ns)
    _PATCH_ROUTE_TIMING_CALLS[route] = _PATCH_ROUTE_TIMING_CALLS.get(route, 0) + 1


def get_dsv4_sparse_mla_patch_counters() -> dict[str, object]:
    """Return route counters for the flash_mla monkey-patch path.

    SGLang's native DeepSeek-V4 backend counters cover the direct integration
    path.  This surface covers the sitecustomize monkey patch used by
    experimental DSv4 rows4 prefill routing, so serving artifacts can prove
    whether a run actually hit the intended B12X path.
    """

    reason_counts: dict[str, int] = {}
    route_counts: dict[str, int] = {}
    capture_counts: dict[str, int] = {}
    top_shapes: list[dict[str, object]] = []
    for (
        route,
        reason,
        q_shape,
        q_dtype,
        k_shape,
        k_dtype,
        extra_k_shape,
        indices_shape,
        topk_shape,
        extra_indices_shape,
        capturing,
    ), count in _PATCH_ROUTE_COUNTS.items():
        count = int(count)
        reason_key = f"{route}|{reason}"
        reason_counts[reason_key] = reason_counts.get(reason_key, 0) + count
        route_counts[route] = route_counts.get(route, 0) + count
        capture_key = f"{route}|capturing={int(capturing)}"
        capture_counts[capture_key] = capture_counts.get(capture_key, 0) + count
        top_shapes.append(
            {
                "route": route,
                "reason": reason,
                "q_shape": [int(dim) for dim in q_shape],
                "q_dtype": q_dtype,
                "k_shape": [int(dim) for dim in k_shape],
                "k_dtype": k_dtype,
                "extra_k_shape": None
                if extra_k_shape is None
                else [int(dim) for dim in extra_k_shape],
                "indices_shape": None
                if indices_shape is None
                else [int(dim) for dim in indices_shape],
                "topk_shape": None
                if topk_shape is None
                else [int(dim) for dim in topk_shape],
                "extra_indices_shape": None
                if extra_indices_shape is None
                else [int(dim) for dim in extra_indices_shape],
                "capturing": bool(capturing),
                "count": count,
            }
        )
    top_shapes.sort(key=lambda item: int(item["count"]), reverse=True)

    timings: dict[str, dict[str, float | int]] = {}
    for route, total_ns in _PATCH_ROUTE_TIMING_NS.items():
        calls = int(_PATCH_ROUTE_TIMING_CALLS.get(route, 0))
        timings[route] = {
            "calls": calls,
            "total_ms": float(total_ns) / 1_000_000.0,
            "mean_us": (float(total_ns) / 1_000.0 / calls) if calls else 0.0,
        }

    return {
        "enabled": _enabled(),
        "decode_enabled": _decode_enabled(),
        "prefill_rows4_union_enabled": _prefill_rows4_union_enabled(),
        "prefill_rows4_direct_enabled": _prefill_rows4_direct_enabled(),
        "calls": int(_PATCH_CALLS),
        "eligible_calls": int(_PATCH_ELIGIBLE_CALLS),
        "rows4_prefill_hits": int(_PATCH_ROWS4_PREFILL_HITS),
        "decode_hits": int(_PATCH_DECODE_HITS),
        "fallback_calls": int(_PATCH_FALLBACK_CALLS),
        "dryrun_fallbacks": int(_PATCH_DRYRUN_FALLBACKS),
        "rows4_prefill_workspace_entries": len(_ROWS4_PREFILL_WORKSPACES),
        "rows4_prefill_workspace_allocs": int(_PATCH_ROWS4_PREFILL_WORKSPACE_ALLOCS),
        "rows4_prefill_capture_misses": int(_PATCH_ROWS4_PREFILL_CAPTURE_MISSES),
        "reason_counts": dict(sorted(reason_counts.items())),
        "route_counts": dict(sorted(route_counts.items())),
        "capture_counts": dict(sorted(capture_counts.items())),
        "top_shapes": top_shapes[:32],
        "timing_enabled": _route_timing_enabled(),
        "cpu_enqueue_timing": dict(sorted(timings.items())),
    }


def _matches_dsv4_decode_contract(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: Optional[torch.Tensor],
    head_dim_v: int,
    is_fp8_kvcache: bool,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
) -> bool:
    """Return True if (q, k_cache, indices) match the DSv4 sparse decode contract.

    Optionally validates the extra_k_cache (compress-ratio sidecar) shape too:
    when an extra tier is present we require both extra_k_cache and
    extra_indices to be present, with the same packed-byte format as the main
    cache.
    """
    if indices is None:
        return False
    if not is_fp8_kvcache:
        return False
    if not _current_is_sm120():
        return False
    if q.dtype != torch.bfloat16:
        return False
    # sglang passes K cache as torch.float8_e4m3fn; the kernel views it as uint8 internally.
    if k_cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
        return False
    if q.ndim != 4 or k_cache.ndim != 4:
        return False
    if q.shape[-1] != _DSV4_HEAD_DIM:
        return False
    if k_cache.shape[-1] != _DSV4_PACKED_BYTES:
        return False
    if int(head_dim_v) != _DSV4_V_HEAD_DIM:
        return False
    # SGLang passes both decode and chunked-prefill sparse MLA through this
    # singleton sequence dimension.  q.shape[0] is the number of query rows.
    if q.shape[1] != 1:
        return False
    if q.shape[2] not in (16, 64):
        return False
    if q.shape[0] < _min_rows():
        return False
    if q.shape[0] > _max_rows():
        return False
    if extra_k_cache is not None:
        # The standalone kernel handles the extra tier, but the integration
        # merge path uses captured torch elementwise ops and has shown graph
        # replay instability inside the full TP4 server.  Keep production
        # routing conservative unless explicitly opted in for diagnosis.
        if not _allow_extra_tier():
            return False
        if extra_indices_in_kvcache is None:
            return False
        if extra_k_cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
            return False
        if extra_k_cache.ndim != 4:
            return False
        if extra_k_cache.shape[-1] != _DSV4_PACKED_BYTES:
            return False
    return True


def _matches_dsv4_prefill_rows4_union_contract(
    q: torch.Tensor,
    indices: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    extra_k_cache: Optional[torch.Tensor],
    extra_indices_in_kvcache: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
) -> bool:
    """Return True for the exact rows4 prefill fast-path contract."""

    if indices is None or topk_length is None:
        return False
    if q.ndim != 4 or q.shape[1] != 1 or q.shape[2] != 64 or q.shape[-1] != _DSV4_HEAD_DIM:
        return False
    if q.shape[0] < _min_rows():
        return False
    if indices.dtype != torch.int32 or topk_length.dtype != torch.int32:
        return False
    if not indices.is_cuda or not topk_length.is_cuda:
        return False
    if not indices.is_contiguous() or not topk_length.is_contiguous():
        return False
    if indices.reshape(indices.shape[0], -1).shape != (q.shape[0], 128):
        return False
    if topk_length.reshape(-1).shape != (q.shape[0],):
        return False
    extra_present = extra_k_cache is not None
    if extra_present != (extra_indices_in_kvcache is not None) or extra_present != (extra_topk_length is not None):
        return False
    if extra_present:
        assert extra_indices_in_kvcache is not None
        assert extra_topk_length is not None
        if extra_indices_in_kvcache.dtype != torch.int32 or extra_topk_length.dtype != torch.int32:
            return False
        if not extra_indices_in_kvcache.is_cuda or not extra_topk_length.is_cuda:
            return False
        if not extra_indices_in_kvcache.is_contiguous() or not extra_topk_length.is_contiguous():
            return False
        extra_table = extra_indices_in_kvcache.reshape(extra_indices_in_kvcache.shape[0], -1)
        if extra_table.shape[0] != q.shape[0]:
            return False
        if extra_table.shape[1] <= 0 or extra_table.shape[1] > 512:
            return False
        if extra_topk_length.reshape(-1).shape != (q.shape[0],):
            return False
    return True


def _maybe_log_index_reuse(indices: torch.Tensor) -> None:
    """Debug-only sparse-index locality probe for prefill kernel design.

    The production path keeps this completely disabled.  When enabled it syncs a
    bounded prefix of the page table to CPU and reports whether adjacent query
    rows can reuse staged K/V tiles.  That decides whether the next kernel
    should group multiple Q rows per CTA or stay one-row/persistent.
    """

    global _ANALYZE_LOGGED
    if not _analyze_indices_enabled():
        return
    with _ANALYZE_LOG_LOCK:
        if _ANALYZE_LOGGED:
            return
        _ANALYZE_LOGGED = True
    try:
        import sys

        rows = min(_analyze_rows(), int(indices.shape[0]))
        flat = indices[:rows].reshape(rows, -1).detach().to(torch.int32).cpu()
        if rows < 2 or flat.shape[1] == 0:
            sys.stderr.write(
                f"[b12x MLA index reuse] insufficient rows={rows} width={flat.shape[1]}\n"
            )
            return

        exact = 0
        pair_jaccard: list[float] = []
        for i in range(rows - 1):
            a = flat[i]
            b = flat[i + 1]
            if torch.equal(a, b):
                exact += 1
            aset = set(int(x) for x in a.tolist() if int(x) >= 0)
            bset = set(int(x) for x in b.tolist() if int(x) >= 0)
            union = len(aset | bset)
            pair_jaccard.append((len(aset & bset) / union) if union else 1.0)

        # Four-row window reuse is the practical CTA grouping candidate.
        window4_jaccard: list[float] = []
        for i in range(max(0, rows - 3)):
            sets = [
                set(int(x) for x in flat[j].tolist() if int(x) >= 0)
                for j in range(i, i + 4)
            ]
            union = set().union(*sets)
            inter = set.intersection(*sets) if sets else set()
            window4_jaccard.append((len(inter) / len(union)) if union else 1.0)

        pair_mean = sum(pair_jaccard) / len(pair_jaccard)
        pair_min = min(pair_jaccard)
        win4_mean = (
            sum(window4_jaccard) / len(window4_jaccard)
            if window4_jaccard
            else float("nan")
        )
        sys.stderr.write(
            "[b12x MLA index reuse] "
            f"rows={rows} width={flat.shape[1]} "
            f"adjacent_exact={exact}/{rows - 1} "
            f"adjacent_jaccard_mean={pair_mean:.4f} "
            f"adjacent_jaccard_min={pair_min:.4f} "
            f"window4_intersection_over_union_mean={win4_mean:.4f} "
            f"row0_first8={flat[0, :8].tolist()} row1_first8={flat[1, :8].tolist()}\n"
        )
    except Exception as exc:  # noqa: BLE001
        import sys

        sys.stderr.write(f"[b12x MLA index reuse] failed: {exc!r}\n")


def _make_live_cache_view(
    *,
    pages: int,
    page_block: int,
    physical_stride: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate a zero-filled cosmetic DSv4 page-major cache view.

    The live SGLang layout is a ``(pages, page_block, 1, 584)`` view over a
    page-major byte arena.  Main pages have one padding byte per token
    (256 * 585 = 149760 physical bytes).  Extra tiers use the same useful row
    stride but different physical page strides.  Prewarming this exact stride
    shape avoids first-use CuTe launcher compilation during SGLang CUDA graph
    capture.
    """

    useful_bytes = page_block * _DSV4_PACKED_BYTES
    if physical_stride < useful_bytes:
        raise ValueError(
            f"physical_stride={physical_stride} does not fit useful bytes={useful_bytes}"
        )
    if physical_stride % 4 != 0:
        raise ValueError(f"physical_stride must be 4-byte aligned, got {physical_stride}")
    storage = torch.zeros((pages, physical_stride), dtype=torch.uint8, device=device)
    return torch.as_strided(
        storage,
        size=(pages, page_block, 1, _DSV4_PACKED_BYTES),
        stride=(physical_stride, _DSV4_PACKED_BYTES, _DSV4_PACKED_BYTES, 1),
    )


class _Rows4PrefillWorkspace:
    """Reusable DSv4 rows4 prefill buffers for graph-safe routing."""

    def __init__(
        self,
        *,
        rows: int,
        extra_width: int,
        heads: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        rows = _ceil_rows4(rows)
        if rows <= 0:
            raise ValueError(f"rows4 workspace rows must be positive, got {rows}")
        heads = int(heads)
        if heads <= 0 or heads > _ROWS4_PREFILL_HEADS or heads % 16 != 0:
            raise ValueError(
                f"rows4 workspace heads must be a positive multiple of 16 up to "
                f"{_ROWS4_PREFILL_HEADS}, got {heads}"
            )
        if extra_width < 0 or extra_width > _ROWS4_PREFILL_MAX_EXTRA_WIDTH:
            raise ValueError(
                f"rows4 workspace extra_width must be in [0,{_ROWS4_PREFILL_MAX_EXTRA_WIDTH}], "
                f"got {extra_width}"
            )
        self.rows = rows
        self.extra_width = int(extra_width)
        self.heads = heads
        self.device = device
        self.dtype = dtype
        groups = rows // _ROWS4
        self.q_all = torch.empty(
            (rows, heads, _DSV4_V_HEAD_DIM),
            dtype=dtype,
            device=device,
        )
        self.page_table = torch.zeros(
            (rows, _ROWS4_PREFILL_MAIN_WIDTH),
            dtype=torch.int32,
            device=device,
        )
        self.active = torch.zeros((rows,), dtype=torch.int32, device=device)
        self.union_indices = torch.empty(
            (groups, _ROWS4 * _ROWS4_PREFILL_MAIN_WIDTH),
            dtype=torch.int32,
            device=device,
        )
        self.union_masks = torch.empty_like(self.union_indices)
        self.union_counts = torch.empty((groups,), dtype=torch.int32, device=device)

        self.extra_page_table = torch.zeros(
            (rows, self.extra_width),
            dtype=torch.int32,
            device=device,
        )
        self.extra_active = torch.zeros((rows,), dtype=torch.int32, device=device)
        self.extra_union_indices = torch.empty(
            (groups, _ROWS4 * self.extra_width),
            dtype=torch.int32,
            device=device,
        )
        self.extra_union_masks = torch.empty_like(self.extra_union_indices)
        self.extra_union_counts = torch.empty((groups,), dtype=torch.int32, device=device)

        self.output = torch.empty(
            (rows, heads, _DSV4_V_HEAD_DIM),
            dtype=dtype,
            device=device,
        )
        self.lse_log2 = torch.empty(
            (rows, heads),
            dtype=torch.float32,
            device=device,
        )
        self.lse = torch.empty_like(self.lse_log2)
        self.sink_f32 = torch.empty(
            (1, heads),
            dtype=torch.float32,
            device=device,
        )
        self.sink_scratch = torch.empty_like(self.lse_log2)
        self.sink_scale = torch.empty_like(self.lse_log2)
        self.sink_scale_cast = torch.empty(
            (rows, heads),
            dtype=dtype,
            device=device,
        )


def _get_rows4_prefill_workspace(
    *,
    rows: int,
    extra_width: int,
    heads: int,
    device: torch.device,
    dtype: torch.dtype,
    capturing: bool,
) -> _Rows4PrefillWorkspace | None:
    global _PATCH_ROWS4_PREFILL_WORKSPACE_ALLOCS
    global _PATCH_ROWS4_PREFILL_CAPTURE_MISSES

    bucket_rows = _rows4_bucket_for(_ceil_rows4(rows))
    device_index = device.index if device.type == "cuda" else None
    key = (device_index, str(dtype), bucket_rows, int(extra_width), int(heads))
    workspace = _ROWS4_PREFILL_WORKSPACES.get(key)
    if workspace is not None:
        return workspace
    if capturing:
        _PATCH_ROWS4_PREFILL_CAPTURE_MISSES += 1
        return None
    with _ROWS4_PREFILL_WORKSPACE_LOCK:
        workspace = _ROWS4_PREFILL_WORKSPACES.get(key)
        if workspace is None:
            workspace = _Rows4PrefillWorkspace(
                rows=bucket_rows,
                extra_width=int(extra_width),
                heads=int(heads),
                device=device,
                dtype=dtype,
            )
            _ROWS4_PREFILL_WORKSPACES[key] = workspace
            _PATCH_ROWS4_PREFILL_WORKSPACE_ALLOCS += 1
        return workspace


def _run_dsv4_sparse_mla_prefill_rows4_workspace(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink: torch.Tensor | None,
    sm_scale: float,
    v_head_dim: int,
    extra_k_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    capturing: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    _prepare_prefill_rows4_union_runtime()

    from b12x.attention.mla.kernel_dsv4_prefill import (
        run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel,
        run_sparse_mla_prefill_rows4_heads16_union_kernel,
    )
    from b12x.attention.mla.prefill_union import (
        build_sparse_mla_prefill_rows4_union_tables_cuda_into,
    )

    rows = int(q.shape[0])
    if int(v_head_dim) != _DSV4_V_HEAD_DIM:
        return None

    q_src = q[:, 0, :, :]
    heads = int(q_src.shape[1])
    if heads <= 0 or heads > _ROWS4_PREFILL_HEADS or heads % 16 != 0:
        return None
    page_src = indices.reshape(rows, -1)
    active_src = topk_length.reshape(-1)
    if page_src.shape != (rows, _ROWS4_PREFILL_MAIN_WIDTH):
        return None
    if active_src.shape != (rows,):
        return None
    if page_src.dtype != torch.int32 or active_src.dtype != torch.int32:
        return None
    if page_src.device != q.device or active_src.device != q.device:
        return None
    if not page_src.is_contiguous() or not active_src.is_contiguous():
        return None

    extra_width = 0
    extra_page_src = None
    extra_active_src = None
    if extra_k_cache is not None:
        if extra_indices is None or extra_topk_length is None:
            return None
        extra_page_src = extra_indices.reshape(rows, -1)
        extra_active_src = extra_topk_length.reshape(-1)
        extra_width = int(extra_page_src.shape[1])
        if extra_width <= 0 or extra_width > _ROWS4_PREFILL_MAX_EXTRA_WIDTH:
            return None
        if extra_active_src.shape != (rows,):
            return None
        if extra_page_src.dtype != torch.int32 or extra_active_src.dtype != torch.int32:
            return None
        if extra_page_src.device != q.device or extra_active_src.device != q.device:
            return None
        if not extra_page_src.is_contiguous() or not extra_active_src.is_contiguous():
            return None

    workspace = _get_rows4_prefill_workspace(
        rows=rows,
        extra_width=extra_width,
        heads=heads,
        device=q.device,
        dtype=q.dtype,
        capturing=capturing,
    )
    if workspace is None:
        return None

    bucket_rows = int(workspace.rows)
    groups = bucket_rows // _ROWS4
    q_all = workspace.q_all[:bucket_rows]
    page_table = workspace.page_table[:bucket_rows]
    active = workspace.active[:bucket_rows]
    union_indices = workspace.union_indices[:groups]
    union_masks = workspace.union_masks[:groups]
    union_counts = workspace.union_counts[:groups]
    output = workspace.output[:bucket_rows]
    lse_log2 = workspace.lse_log2[:bucket_rows]

    q_all[:rows].copy_(q_src)
    page_table[:rows].copy_(page_src)
    active[:rows].copy_(active_src)
    if rows < bucket_rows:
        page_table[rows:bucket_rows].fill_(-1)
        active[rows:bucket_rows].zero_()

    build_sparse_mla_prefill_rows4_union_tables_cuda_into(
        page_table_1=page_table,
        active_token_counts=active,
        union_indices=union_indices,
        union_masks=union_masks,
        union_counts=union_counts,
    )

    if extra_k_cache is None:
        run_sparse_mla_prefill_rows4_heads16_union_kernel(
            q_all=q_all,
            kv_cache=k_cache,
            union_indices=union_indices,
            union_masks=union_masks,
            union_counts=union_counts,
            sm_scale=float(sm_scale),
            output=output,
            lse_output=lse_log2,
        )
    else:
        assert extra_page_src is not None
        assert extra_active_src is not None
        extra_page_table = workspace.extra_page_table[:bucket_rows]
        extra_active = workspace.extra_active[:bucket_rows]
        extra_union_indices = workspace.extra_union_indices[:groups]
        extra_union_masks = workspace.extra_union_masks[:groups]
        extra_union_counts = workspace.extra_union_counts[:groups]

        extra_page_table[:rows].copy_(extra_page_src)
        extra_active[:rows].copy_(extra_active_src)
        if rows < bucket_rows:
            extra_page_table[rows:bucket_rows].fill_(-1)
            extra_active[rows:bucket_rows].zero_()
        build_sparse_mla_prefill_rows4_union_tables_cuda_into(
            page_table_1=extra_page_table,
            active_token_counts=extra_active,
            union_indices=extra_union_indices,
            union_masks=extra_union_masks,
            union_counts=extra_union_counts,
        )
        run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
            q_all=q_all,
            kv_cache=k_cache,
            union_indices=union_indices,
            union_masks=union_masks,
            union_counts=union_counts,
            extra_kv_cache=extra_k_cache,
            extra_union_indices=extra_union_indices,
            extra_union_masks=extra_union_masks,
            extra_union_counts=extra_union_counts,
            sm_scale=float(sm_scale),
            output=output,
            lse_output=lse_log2,
        )

    out_live = output[:rows]
    lse_live = workspace.lse[:rows]
    torch.mul(lse_log2[:rows], _LN2, out=lse_live)
    if attn_sink is not None:
        if attn_sink.numel() < heads:
            return None
        workspace.sink_f32[:, :heads].copy_(attn_sink[:heads].reshape(1, heads))
        sink = workspace.sink_f32[:, :heads]
        scratch = workspace.sink_scratch[:rows]
        scale = workspace.sink_scale[:rows]
        scale_cast = workspace.sink_scale_cast[:rows]
        torch.sub(lse_live, sink, out=scratch)
        torch.sigmoid(scratch, out=scale)
        scale_cast.copy_(scale)
        out_live.mul_(scale_cast.unsqueeze(-1))
        torch.logaddexp(lse_live, sink, out=lse_live)
    return out_live.unsqueeze(1), lse_live.unsqueeze(1)


def _prewarm_dsv4_sparse_mla_decode() -> None:
    """Compile and launch the known live DSv4 MLA shapes before graph capture."""

    from b12x.cute.sm120.sparse_mla_decode_dsv4 import run_dsv4_sparse_mla_decode

    if not torch.cuda.is_available():
        return
    device_index = int(torch.cuda.current_device())
    device = torch.device("cuda", device_index)
    sm_scale = _DSV4_HEAD_DIM ** -0.5
    main_pages = _prewarm_page_count(_ENV_PREWARM_MAIN_PAGES, 508)
    main_cache = _make_live_cache_view(
        pages=main_pages,
        page_block=256,
        physical_stride=149760,
        device=device,
    )

    decode_specs = _decode_prewarm_specs()
    prefill_specs = _prefill_prewarm_specs()
    if _verbose():
        logger.info(
            "b12x DSv4 cuteDSL sparse MLA prewarm specs: decode=%s rows4_prefill=%s",
            decode_specs,
            prefill_specs,
        )

    if _decode_enabled():
        for rows, heads in decode_specs:
            sink = torch.zeros((heads,), dtype=torch.float32, device=device)
            q = torch.zeros(
                (rows, 1, heads, _DSV4_HEAD_DIM), dtype=torch.bfloat16, device=device
            )
            main_idx = torch.zeros((rows, 128), dtype=torch.int32, device=device)
            main_len = torch.full((rows,), 128, dtype=torch.int32, device=device)

            with _prewarm_interprocess_lock(device_index, f"main-r{rows}-h{heads}"):
                out, lse = run_dsv4_sparse_mla_decode(
                    q=q,
                    k_cache=main_cache,
                    indices=main_idx,
                    topk_length=main_len,
                    attn_sink=sink,
                    sm_scale=sm_scale,
                    v_head_dim=_DSV4_V_HEAD_DIM,
                )
                torch.cuda.synchronize()
                if not torch.isfinite(out).all() or not torch.isfinite(lse).all():
                    raise RuntimeError(
                        "DSv4 sparse MLA main-tier prewarm produced non-finite output "
                        f"for rows={rows}, heads={heads}"
                    )
            del q, main_idx, main_len, out, lse, sink

    # Extra-tier integration is opt-in because its graph-captured merge path is
    # not production-stable yet.
    if _decode_enabled() and _allow_extra_tier():
        extra_pages = _prewarm_page_count(_ENV_PREWARM_EXTRA_PAGES, 5071)
        for extra_page_block, extra_physical_stride, extra_width in (
            (64, 37440, 512),
            (2, 1728, 320),
        ):
            extra_cache = _make_live_cache_view(
                pages=extra_pages,
                page_block=extra_page_block,
                physical_stride=extra_physical_stride,
                device=device,
            )
            for rows, heads in decode_specs:
                sink = torch.zeros((heads,), dtype=torch.float32, device=device)
                q = torch.zeros(
                    (rows, 1, heads, _DSV4_HEAD_DIM),
                    dtype=torch.bfloat16,
                    device=device,
                )
                main_idx = torch.zeros((rows, 128), dtype=torch.int32, device=device)
                main_len = torch.full((rows,), 128, dtype=torch.int32, device=device)
                extra_idx = torch.zeros((rows, extra_width), dtype=torch.int32, device=device)
                extra_len = torch.full((rows,), extra_width, dtype=torch.int32, device=device)
                lock_key = (
                    f"extra-pb{extra_page_block}-w{extra_width}-r{rows}-h{heads}"
                )
                with _prewarm_interprocess_lock(device_index, lock_key):
                    out, lse = run_dsv4_sparse_mla_decode(
                        q=q,
                        k_cache=main_cache,
                        indices=main_idx,
                        topk_length=main_len,
                        attn_sink=sink,
                        sm_scale=sm_scale,
                        v_head_dim=_DSV4_V_HEAD_DIM,
                        extra_k_cache=extra_cache,
                        extra_indices=extra_idx,
                        extra_topk_length=extra_len,
                    )
                    torch.cuda.synchronize()
                    if not torch.isfinite(out).all() or not torch.isfinite(lse).all():
                        raise RuntimeError(
                            "DSv4 sparse MLA extra-tier prewarm produced non-finite "
                            f"output for rows={rows}, heads={heads}, "
                            f"extra_page_block={extra_page_block}"
                        )
                del q, main_idx, main_len, extra_idx, extra_len, out, lse, sink
            del extra_cache

    if _prefill_rows4_union_enabled() or _prefill_rows4_direct_enabled():
        _prepare_prefill_rows4_union_runtime()
        for rows, heads in prefill_specs:
            sink = torch.zeros((heads,), dtype=torch.float32, device=device)
            q = torch.zeros(
                (rows, 1, heads, _DSV4_HEAD_DIM),
                dtype=torch.bfloat16,
                device=device,
            )
            main_idx = torch.zeros(
                (rows, _ROWS4_PREFILL_MAIN_WIDTH), dtype=torch.int32, device=device
            )
            main_len = torch.full(
                (rows,), _ROWS4_PREFILL_MAIN_WIDTH, dtype=torch.int32, device=device
            )
            with _prewarm_interprocess_lock(device_index, f"rows4-main-r{rows}-h{heads}"):
                result = _run_dsv4_sparse_mla_prefill_rows4_workspace(
                    q=q,
                    k_cache=main_cache,
                    indices=main_idx,
                    topk_length=main_len,
                    attn_sink=sink,
                    sm_scale=sm_scale,
                    v_head_dim=_DSV4_V_HEAD_DIM,
                    capturing=False,
                )
                torch.cuda.synchronize()
                if result is None:
                    raise RuntimeError(
                        "DSv4 rows4 prefill main-tier prewarm failed "
                        f"for rows={rows}, heads={heads}"
                    )
                out, lse = result
                if not torch.isfinite(out).all() or not torch.isfinite(lse).all():
                    raise RuntimeError(
                        "DSv4 rows4 prefill main-tier prewarm produced non-finite "
                        f"output for rows={rows}, heads={heads}"
                    )
            del q, main_idx, main_len, out, lse, sink

        if _allow_extra_tier():
            extra_pages = _prewarm_page_count(_ENV_PREWARM_EXTRA_PAGES, 5071)
            for extra_page_block, extra_physical_stride, extra_width in (
                (64, 37440, 512),
                (2, 1728, 320),
            ):
                extra_cache = _make_live_cache_view(
                    pages=extra_pages,
                    page_block=extra_page_block,
                    physical_stride=extra_physical_stride,
                    device=device,
                )
                for rows, heads in prefill_specs:
                    sink = torch.zeros((heads,), dtype=torch.float32, device=device)
                    q = torch.zeros(
                        (rows, 1, heads, _DSV4_HEAD_DIM),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    main_idx = torch.zeros(
                        (rows, _ROWS4_PREFILL_MAIN_WIDTH),
                        dtype=torch.int32,
                        device=device,
                    )
                    main_len = torch.full(
                        (rows,),
                        _ROWS4_PREFILL_MAIN_WIDTH,
                        dtype=torch.int32,
                        device=device,
                    )
                    extra_idx = torch.zeros(
                        (rows, extra_width), dtype=torch.int32, device=device
                    )
                    extra_len = torch.full(
                        (rows,), extra_width, dtype=torch.int32, device=device
                    )
                    lock_key = (
                        f"rows4-extra-pb{extra_page_block}-w{extra_width}"
                        f"-r{rows}-h{heads}"
                    )
                    with _prewarm_interprocess_lock(device_index, lock_key):
                        result = _run_dsv4_sparse_mla_prefill_rows4_workspace(
                            q=q,
                            k_cache=main_cache,
                            indices=main_idx,
                            topk_length=main_len,
                            attn_sink=sink,
                            sm_scale=sm_scale,
                            v_head_dim=_DSV4_V_HEAD_DIM,
                            extra_k_cache=extra_cache,
                            extra_indices=extra_idx,
                            extra_topk_length=extra_len,
                            capturing=False,
                        )
                        torch.cuda.synchronize()
                        if result is None:
                            raise RuntimeError(
                                "DSv4 rows4 prefill extra-tier prewarm failed "
                                f"for rows={rows}, heads={heads}, "
                                f"extra_width={extra_width}"
                            )
                        out, lse = result
                        if not torch.isfinite(out).all() or not torch.isfinite(lse).all():
                            raise RuntimeError(
                                "DSv4 rows4 prefill extra-tier prewarm produced "
                                f"non-finite output for rows={rows}, heads={heads}, "
                                f"extra_width={extra_width}"
                            )
                    del q, main_idx, main_len, extra_idx, extra_len, out, lse, sink
                del extra_cache
    del main_cache
    torch.cuda.empty_cache()


def _lock_path_for_prewarm_shape(base_path: str, shape_key: str | None) -> str:
    if not shape_key:
        return base_path
    safe_key = "".join(ch if ch.isalnum() or ch in "._=-" else "_" for ch in shape_key)
    return f"{base_path}.{safe_key}.lock"


@contextmanager
def _prewarm_interprocess_lock(device_index: int, shape_key: str | None = None):
    """Serialize same-shape CuTe DSL prewarm across scheduler processes.

    Each TP rank enters graph capture in its own process. Without a shared
    lock all ranks can build the same expensive sparse-MLA CuTe shape at the
    same time. Locking by shape avoids that stampede while still allowing
    different ranks to pipeline different prewarm shapes.
    """

    base_path = os.environ.get(
        _ENV_PREWARM_LOCK_PATH,
        "/root/.cache/b12x/dsv4_sparse_mla_decode_prewarm.lock",
    ).strip()
    if base_path.lower() in ("", "0", "false", "no", "off"):
        yield
        return
    path = _lock_path_for_prewarm_shape(base_path, shape_key)

    lock_file = None
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        lock_file = open(path, "a+", encoding="utf-8")
        if _verbose():
            logger.info(
                "b12x DSv4 cuteDSL sparse MLA prewarm waiting for interprocess lock on cuda:%s (%s=%s).",
                device_index,
                _ENV_PREWARM_LOCK_PATH,
                path,
            )
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if _verbose():
            logger.info(
                "b12x DSv4 cuteDSL sparse MLA prewarm acquired interprocess lock on cuda:%s.",
                device_index,
            )
    except Exception as exc:
        if lock_file is not None:
            lock_file.close()
        logger.warning(
            "b12x DSv4 cuteDSL sparse MLA prewarm lock unavailable; proceeding without interprocess serialization: %r",
            exc,
        )
        yield
        return

    try:
        yield
    finally:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            lock_file.close()


def _prewarm_current_device_once() -> bool:
    """Prewarm the current CUDA device once in the scheduler worker process.

    Returns True only when this call actually performed prewarm work.  The
    ``torch.cuda.set_device`` hook can be invoked repeatedly by framework code,
    and logging a successful prewarm on every no-op call makes serving logs look
    like prewarm is still running in the hot path.
    """

    if not torch.cuda.is_available():
        return False
    device_index = int(torch.cuda.current_device())
    with _PREWARM_LOCK:
        if device_index in _PREWARMED_DEVICE_INDICES:
            return False
        _PREWARMED_DEVICE_INDICES.add(device_index)
    try:
        _prewarm_dsv4_sparse_mla_decode()
    except Exception:
        with _PREWARM_LOCK:
            _PREWARMED_DEVICE_INDICES.discard(device_index)
        raise
    return True


def _install_graph_capture_prewarm_hook() -> None:
    """Run MLA prewarm immediately before SGLang CUDA graph capture.

    The patch itself is installed by ``sitecustomize`` before distributed
    initialization, but CuTe compilation and dummy MLA launches must not happen
    from ``torch.cuda.set_device`` during init. Wrapping ``GroupCoordinator``'s
    graph-capture context keeps prewarm after process-group setup and still
    before graph capture records the first sparse-MLA call.
    """

    global _GRAPH_CAPTURE_HOOKED
    with _PREWARM_LOCK:
        if _GRAPH_CAPTURE_HOOKED:
            return
        from sglang.srt.distributed import parallel_state as ps

        current = ps.GroupCoordinator.graph_capture
        if getattr(current, "_b12x_mla_prewarm_hook", False):
            _GRAPH_CAPTURE_HOOKED = True
            return

        original_graph_capture = current

        @contextmanager
        def graph_capture_with_mla_prewarm(self: Any, *args: Any, **kwargs: Any):
            if _prewarm_enabled() and not _dryrun():
                did_prewarm = _prewarm_current_device_once()
                if did_prewarm:
                    logger.info(
                        "b12x DSv4 cuteDSL sparse MLA prewarm complete before graph capture on cuda:%s (%s=1).",
                        torch.cuda.current_device(),
                        _ENV_PREWARM,
                    )
            with original_graph_capture(self, *args, **kwargs) as ctx:
                yield ctx

        graph_capture_with_mla_prewarm._b12x_mla_prewarm_hook = True  # type: ignore[attr-defined]
        ps.GroupCoordinator.graph_capture = graph_capture_with_mla_prewarm
        _GRAPH_CAPTURE_HOOKED = True


def install_dsv4_sparse_mla_decode_prewarm_hook() -> bool:
    """Install only the DSv4 sparse-MLA graph-capture prewarm hook.

    The SGLang direct integration routes at the attention backend instead of
    monkey-patching ``flash_mla_with_kvcache``. It still needs the same
    prewarm-before-capture guard so CuTe import/JIT/allocation does not first
    happen inside CUDA graph capture.
    """

    if not _enabled() or not _prewarm_enabled() or _dryrun():
        return False
    _install_graph_capture_prewarm_hook()
    return True


def _make_wrapper(original: Callable, schedmeta_cls: Any) -> Callable:
    """Return a drop-in replacement for ``flash_mla_with_kvcache`` that
    dispatches the DSv4 sparse path to the b12x cuteDSL kernel.
    """
    from b12x.cute.sm120.sparse_mla_decode_dsv4 import (
        run_dsv4_sparse_mla_decode,
    )

    def flash_mla_with_kvcache(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        block_table: Optional[torch.Tensor],
        cache_seqlens: Optional[torch.Tensor],
        head_dim_v: int,
        tile_scheduler_metadata: Any,
        num_splits: Any = None,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        is_fp8_kvcache: bool = False,
        indices: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
        extra_k_cache: Optional[torch.Tensor] = None,
        extra_indices_in_kvcache: Optional[torch.Tensor] = None,
        topk_length: Optional[torch.Tensor] = None,
        extra_topk_length: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        global _DRYRUN_LOG_COUNT
        global _PATCH_CALLS
        global _PATCH_ELIGIBLE_CALLS
        global _PATCH_ROWS4_PREFILL_HITS
        global _PATCH_DECODE_HITS
        global _PATCH_FALLBACK_CALLS
        global _PATCH_DRYRUN_FALLBACKS
        _PATCH_CALLS += 1
        eligible = _enabled() and _matches_dsv4_decode_contract(
            q, k_cache, indices, head_dim_v, is_fp8_kvcache,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=extra_indices_in_kvcache,
        )
        rows4_prefill_eligible = eligible and _prefill_rows4_dispatch_enabled() and (
            _matches_dsv4_prefill_rows4_union_contract(
                q,
                indices,
                topk_length,
                extra_k_cache,
                extra_indices_in_kvcache,
                extra_topk_length,
            )
        )
        decode_eligible = eligible and _decode_enabled()
        capturing = _current_stream_capturing()
        if eligible:
            _PATCH_ELIGIBLE_CALLS += 1
        if _verbose():
            import sys
            sys.stderr.write(
                f"[b12x MLA cute DBG] eligible={eligible} rows4_prefill={rows4_prefill_eligible} "
                f"decode={decode_eligible} q={tuple(q.shape)}/{q.dtype} "
                f"k={tuple(k_cache.shape)}/{k_cache.dtype} stride={tuple(k_cache.stride())} "
                f"contig={k_cache.is_contiguous()} off={k_cache.storage_offset()} "
                f"head_dim_v={head_dim_v} is_fp8={is_fp8_kvcache} "
                f"indices={None if indices is None else tuple(indices.shape)} "
                f"extra_k={None if extra_k_cache is None else tuple(extra_k_cache.shape)}\n"
            )
        if rows4_prefill_eligible or decode_eligible:
            if indices is not None:
                _maybe_log_index_reuse(indices)
            if _dryrun():
                _PATCH_DRYRUN_FALLBACKS += 1
                _PATCH_FALLBACK_CALLS += 1
                _record_patch_route(
                    route="fallback",
                    reason="dryrun",
                    q=q,
                    k_cache=k_cache,
                    indices=indices,
                    topk_length=topk_length,
                    extra_k_cache=extra_k_cache,
                    extra_indices=extra_indices_in_kvcache,
                    capturing=capturing,
                )
                with _DRYRUN_LOG_LOCK:
                    should_log = _DRYRUN_LOG_COUNT < _dryrun_max_logs()
                    _DRYRUN_LOG_COUNT += 1
                if should_log:
                    import sys

                    def _summary(t: Optional[torch.Tensor]) -> str:
                        if t is None:
                            return "None"
                        return (
                            f"shape={tuple(t.shape)} stride={tuple(t.stride())} "
                            f"dtype={t.dtype} contig={t.is_contiguous()} "
                            f"offset={t.storage_offset()}"
                        )

                    sys.stderr.write(
                        "[b12x MLA cute DRYRUN] falling back to original; "
                        f"q={_summary(q)} k={_summary(k_cache)} "
                        f"indices={_summary(indices)} "
                        f"topk={_summary(topk_length)} "
                        f"attn_sink={_summary(attn_sink)} "
                        f"extra_k={_summary(extra_k_cache)} "
                        f"extra_indices={_summary(extra_indices_in_kvcache)} "
                        f"extra_topk={_summary(extra_topk_length)} "
                        f"head_dim_v={head_dim_v} is_fp8={is_fp8_kvcache}\n"
                    )
                timing_start = time.perf_counter_ns() if _route_timing_enabled() else 0
                try:
                    return original(
                        q=q,
                        k_cache=k_cache,
                        block_table=block_table,
                        cache_seqlens=cache_seqlens,
                        head_dim_v=head_dim_v,
                        tile_scheduler_metadata=tile_scheduler_metadata,
                        num_splits=num_splits,
                        softmax_scale=softmax_scale,
                        causal=causal,
                        is_fp8_kvcache=is_fp8_kvcache,
                        indices=indices,
                        attn_sink=attn_sink,
                        extra_k_cache=extra_k_cache,
                        extra_indices_in_kvcache=extra_indices_in_kvcache,
                        topk_length=topk_length,
                        extra_topk_length=extra_topk_length,
                    )
                finally:
                    if timing_start:
                        _record_route_timing(
                            "fallback", time.perf_counter_ns() - timing_start
                        )
            if softmax_scale is None:
                softmax_scale = q.shape[-1] ** (-0.5)
            # Convert FP8 e4m3fn caches to uint8 BEFORE entering the Triton/torch.compile
            # path — otherwise inductor caches the kernel with FP8 dtype and the int32
            # cast for scale-byte loads fails (cannot cast fp8e4nv to int32).
            original_k_cache_arg = k_cache
            original_extra_k_cache_arg = extra_k_cache
            if k_cache.dtype == torch.float8_e4m3fn:
                k_cache = k_cache.view(torch.uint8)
            if extra_k_cache is not None and extra_k_cache.dtype == torch.float8_e4m3fn:
                extra_k_cache = extra_k_cache.view(torch.uint8)
            if _verbose():
                logger.info(
                    "b12x DSv4 cuteDSL sparse MLA: route=%s q=%s k=%s topk=%s "
                    "sink=%s extra_k=%s extra_topk=%s",
                    "rows4-prefill" if rows4_prefill_eligible else "decode",
                    tuple(q.shape),
                    tuple(k_cache.shape),
                    None if indices is None else tuple(indices.shape),
                    None if attn_sink is None else attn_sink.shape,
                    None if extra_k_cache is None else tuple(extra_k_cache.shape),
                    None if extra_indices_in_kvcache is None
                        else tuple(extra_indices_in_kvcache.shape),
                )
            timing_start = time.perf_counter_ns() if _route_timing_enabled() else 0
            if rows4_prefill_eligible:
                assert indices is not None
                assert topk_length is not None
                result = _run_dsv4_sparse_mla_prefill_rows4_workspace(
                    q=q,
                    k_cache=k_cache,
                    indices=indices,
                    topk_length=topk_length,
                    attn_sink=attn_sink,
                    sm_scale=float(softmax_scale),
                    v_head_dim=int(head_dim_v),
                    extra_k_cache=extra_k_cache,
                    extra_indices=extra_indices_in_kvcache,
                    extra_topk_length=extra_topk_length,
                    capturing=capturing,
                )
                if result is None:
                    _PATCH_FALLBACK_CALLS += 1
                    _record_patch_route(
                        route="fallback",
                        reason="rows4_workspace",
                        q=q,
                        k_cache=k_cache,
                        indices=indices,
                        topk_length=topk_length,
                        extra_k_cache=extra_k_cache,
                        extra_indices=extra_indices_in_kvcache,
                        capturing=capturing,
                    )
                    try:
                        return original(
                            q=q,
                            k_cache=original_k_cache_arg,
                            block_table=block_table,
                            cache_seqlens=cache_seqlens,
                            head_dim_v=head_dim_v,
                            tile_scheduler_metadata=tile_scheduler_metadata,
                            num_splits=num_splits,
                            softmax_scale=softmax_scale,
                            causal=causal,
                            is_fp8_kvcache=is_fp8_kvcache,
                            indices=indices,
                            attn_sink=attn_sink,
                            extra_k_cache=original_extra_k_cache_arg,
                            extra_indices_in_kvcache=extra_indices_in_kvcache,
                            topk_length=topk_length,
                            extra_topk_length=extra_topk_length,
                        )
                    finally:
                        if timing_start:
                            _record_route_timing(
                                "fallback", time.perf_counter_ns() - timing_start
                            )
                _PATCH_ROWS4_PREFILL_HITS += 1
                out, lse = result
                route = "rows4_prefill"
            else:
                _PATCH_DECODE_HITS += 1
                out, lse = run_dsv4_sparse_mla_decode(
                    q=q,
                    k_cache=k_cache,
                    indices=indices,
                    topk_length=topk_length,
                    attn_sink=attn_sink,
                    sm_scale=float(softmax_scale),
                    v_head_dim=int(head_dim_v),
                    extra_k_cache=extra_k_cache,
                    extra_indices=extra_indices_in_kvcache,
                    extra_topk_length=extra_topk_length,
                )
                route = "decode"
            _record_patch_route(
                route=route,
                reason="hit",
                q=q,
                k_cache=k_cache,
                indices=indices,
                topk_length=topk_length,
                extra_k_cache=extra_k_cache,
                extra_indices=extra_indices_in_kvcache,
                capturing=capturing,
            )
            if timing_start:
                _record_route_timing(route, time.perf_counter_ns() - timing_start)
            return out, lse

        # Fallback: original (V1-patched) path.
        _PATCH_FALLBACK_CALLS += 1
        fallback_reason = "decode_contract" if _enabled() else "disabled"
        if eligible and _prefill_rows4_union_enabled() and not rows4_prefill_eligible:
            fallback_reason = "rows4_contract"
        _record_patch_route(
            route="fallback",
            reason=fallback_reason,
            q=q,
            k_cache=k_cache,
            indices=indices,
            topk_length=topk_length,
            extra_k_cache=extra_k_cache,
            extra_indices=extra_indices_in_kvcache,
            capturing=capturing,
        )
        timing_start = time.perf_counter_ns() if _route_timing_enabled() else 0
        try:
            return original(
                q=q,
                k_cache=k_cache,
                block_table=block_table,
                cache_seqlens=cache_seqlens,
                head_dim_v=head_dim_v,
                tile_scheduler_metadata=tile_scheduler_metadata,
                num_splits=num_splits,
                softmax_scale=softmax_scale,
                causal=causal,
                is_fp8_kvcache=is_fp8_kvcache,
                indices=indices,
                attn_sink=attn_sink,
                extra_k_cache=extra_k_cache,
                extra_indices_in_kvcache=extra_indices_in_kvcache,
                topk_length=topk_length,
                extra_topk_length=extra_topk_length,
            )
        finally:
            if timing_start:
                _record_route_timing("fallback", time.perf_counter_ns() - timing_start)

    flash_mla_with_kvcache.__wrapped__ = original  # type: ignore[attr-defined]
    return flash_mla_with_kvcache


def apply_dsv4_sparse_mla_decode_patch() -> bool:
    """Idempotently install the b12x DSv4 cuteDSL sparse MLA decode wrapper.

    Returns True if the patch is now live (or was already live), False if
    skipped (env var not set, no SM_120 GPU, or flash_mla unavailable).
    """
    global _PATCH_APPLIED
    with _PATCH_LOCK:
        if _PATCH_APPLIED:
            return True
        if not _enabled():
            if _verbose():
                logger.info(
                    "b12x DSv4 cuteDSL patch: gated OFF (set %s=1 to enable)",
                    _ENV_ENABLE_PRIMARY,
                )
            return False
        os.environ.setdefault(_ENV_KERNEL_ENABLE, "1")
        try:
            import flash_mla
            from flash_mla import flash_mla_interface as _fmi
        except ImportError:
            logger.warning("b12x DSv4 cuteDSL patch: flash_mla not importable")
            return False

        original = getattr(_fmi, "flash_mla_with_kvcache", None)
        if original is None:
            logger.warning("b12x DSv4 cuteDSL patch: flash_mla_with_kvcache missing")
            return False

        schedmeta_cls = getattr(_fmi, "FlashMLASchedMeta", None)
        wrapped = _make_wrapper(original, schedmeta_cls)
        _fmi.flash_mla_with_kvcache = wrapped
        flash_mla.flash_mla_with_kvcache = wrapped  # type: ignore[attr-defined]

        try:
            from vllm.third_party.flashmla import flash_mla_interface as _vfmi  # type: ignore
            v_original = getattr(_vfmi, "flash_mla_with_kvcache", None)
            if v_original is not None:
                v_schedmeta = getattr(_vfmi, "FlashMLASchedMeta", None)
                _vfmi.flash_mla_with_kvcache = _make_wrapper(v_original, v_schedmeta)
        except ImportError:
            pass

        _PATCH_APPLIED = True
        logger.info(
            "b12x DSv4 cuteDSL sparse MLA patch installed (%s=1).",
            _ENV_ENABLE_PRIMARY,
        )
        if _enabled() and _prewarm_enabled() and not _dryrun():
            _install_graph_capture_prewarm_hook()
            if _verbose():
                logger.info(
                    "b12x DSv4 cuteDSL sparse MLA decode prewarm deferred until graph capture"
                )
        elif _verbose() and _is_launch_server_parent_process():
            logger.info(
                "b12x DSv4 cuteDSL sparse MLA decode prewarm skipped in parent launcher"
            )
        return True


# Convenience export
__all__ = [
    "apply_dsv4_sparse_mla_decode_patch",
    "get_dsv4_sparse_mla_patch_counters",
    "install_dsv4_sparse_mla_decode_prewarm_hook",
]
