"""SM120 B12X replacement for DSv4 compressed C4-indexer logits.

SGLang's DeepSeek-V4 compressed attention path can route C4-indexer logits
through TileLang, a torch fallback, or DeepGEMM. DeepGEMM's paged-MQA metadata
builder asserts on SM120, so this env-gated patch keeps SGLang's call contract
while replacing that boundary with B12X's NSA-indexer schedule and logits
kernels.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import Any

import torch


_APPLIED = False
_PREWARM_PATCHED = False
_PREWARMED_DEVICES: set[int] = set()
_LOGGED_HIT = False
_LOGGED_ROW_LIMIT_FALLBACK = False
_WORKSPACE_CACHE: dict[tuple[Any, ...], Any] = {}
_INDEXER_PAGE_SIZE = 64
_WORKSPACE_MIN_ROWS = 0
_WORKSPACE_MIN_PAGES = 0


_DEFAULT_ROW_BUCKETS = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
)


def _enabled() -> bool:
    return os.environ.get("B12X_DSV4_COMPRESSED_INDEXER", "0").lower() in {
        "1",
        "true",
        "yes",
    }


def _verbose() -> bool:
    return os.environ.get("B12X_DSV4_COMPRESSED_INDEXER_VERBOSE", "0").lower() in {
        "1",
        "true",
        "yes",
    }


def _log_once(message: str) -> None:
    global _LOGGED_HIT
    if _LOGGED_HIT or not _verbose():
        return
    sys.stderr.write(f"[b12x/compressed_indexer] {message}\n")
    _LOGGED_HIT = True


def _log_verbose(message: str) -> None:
    if _verbose():
        sys.stderr.write(f"[b12x/compressed_indexer] {message}\n")


def _workspace_enabled() -> bool:
    return os.environ.get("B12X_DSV4_COMPRESSED_INDEXER_WORKSPACE", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _prewarm_enabled() -> bool:
    return os.environ.get("B12X_DSV4_COMPRESSED_INDEXER_PREWARM", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _truthy(value: str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    return value.lower() not in {"", "0", "false", "no"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return int(default)
    return int(raw)


def _row_buckets() -> tuple[int, ...]:
    raw = os.environ.get("B12X_DSV4_COMPRESSED_INDEXER_ROW_BUCKETS")
    if not raw:
        return _DEFAULT_ROW_BUCKETS
    values = []
    for item in raw.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value > 0:
            values.append(value)
    if not values:
        return _DEFAULT_ROW_BUCKETS
    return tuple(sorted(set(values)))


def _bucket_rows(rows: int) -> int:
    rows = max(int(rows), 1)
    for bucket in _row_buckets():
        if rows <= bucket:
            return int(bucket)
    return rows


def _max_workspace_rows() -> int:
    return max(
        _WORKSPACE_MIN_ROWS,
        _env_int("B12X_DSV4_COMPRESSED_INDEXER_MAX_ROWS", 0),
        0,
    )


def _max_workspace_pages() -> int:
    return max(
        _WORKSPACE_MIN_PAGES,
        _env_int("B12X_DSV4_COMPRESSED_INDEXER_MAX_PAGES", 0),
        0,
    )


def _env_context_length() -> int | None:
    for name in (
        "B12X_DSV4_COMPRESSED_INDEXER_CONTEXT_LENGTH",
        "CONTEXT_LENGTH",
        "MAX_MODEL_LEN",
    ):
        raw = os.environ.get(name)
        if raw:
            try:
                value = int(raw)
            except ValueError:
                continue
            if value > 0:
                return value
    return None


def _configured_prefill_rows(server_args: Any) -> int | None:
    candidates: list[int] = []
    for name in ("CHUNKED_PREFILL_SIZE", "MAX_PREFILL_TOKENS"):
        raw = os.environ.get(name)
        if raw:
            try:
                value = int(raw)
            except ValueError:
                continue
            if value > 0:
                candidates.append(value)
    if server_args is not None:
        for name in ("chunked_prefill_size", "max_prefill_tokens"):
            value = getattr(server_args, name, None)
            if value is None:
                continue
            try:
                value_int = int(value)
            except (TypeError, ValueError):
                continue
            if value_int > 0:
                candidates.append(value_int)
    return min(candidates) if candidates else None


def _workspace_rows(rows: int) -> int:
    rows = max(int(rows), 1)
    return _bucket_rows(rows)


def _workspace_row_limit() -> int:
    return _max_workspace_rows()


def _q_rows_from_logits_call(args: tuple[Any, ...], kwargs: dict[str, Any]) -> int | None:
    q_fp8 = kwargs.get("q_fp8")
    if q_fp8 is None and args:
        q_fp8 = args[0]
    if not isinstance(q_fp8, torch.Tensor) or q_fp8.ndim < 1:
        return None
    return int(q_fp8.shape[0])


def _rows_exceed_workspace_limit(q_rows: int | None) -> bool:
    if q_rows is None:
        return False
    row_limit = _workspace_row_limit()
    return row_limit > 0 and int(q_rows) > int(row_limit)


def _log_row_limit_fallback(q_rows: int | None) -> None:
    global _LOGGED_ROW_LIMIT_FALLBACK
    if _LOGGED_ROW_LIMIT_FALLBACK:
        return
    _LOGGED_ROW_LIMIT_FALLBACK = True
    sys.stderr.write(
        "[b12x/compressed_indexer] falling back to native logits path because "
        f"q_rows={q_rows} exceeds B12X_DSV4_COMPRESSED_INDEXER_MAX_ROWS="
        f"{_workspace_row_limit()}; reduce piecewise graph tokens or raise the "
        "workspace cap only when memory headroom supports it.\n"
    )


def _workspace_pages(max_pages: int) -> int:
    pages = max(int(max_pages), 1)
    max_pages_floor = _max_workspace_pages()
    if max_pages_floor > 0 and pages <= max_pages_floor:
        return max_pages_floor
    return pages


def _workspace_key(
    *,
    q_rows: int,
    num_heads: int,
    max_pages: int,
    page_size: int,
    device: torch.device,
) -> tuple[Any, ...]:
    row_capacity = _workspace_rows(q_rows)
    return (
        device.type,
        device.index,
        int(row_capacity),
        int(num_heads),
        int(max_pages),
        int(page_size),
    )


def _tensor_contract(tensor: torch.Tensor) -> str:
    return (
        f"shape={tuple(tensor.shape)} stride={tuple(tensor.stride())} "
        f"dtype={tensor.dtype} device={tensor.device}"
    )


def _get_workspace(
    *,
    q_rows: int,
    num_heads: int,
    max_pages: int,
    page_size: int,
    device: torch.device,
):
    from b12x.integration.mla import B12XAttentionWorkspace

    row_capacity = _workspace_rows(q_rows)
    page_capacity = _workspace_pages(max_pages)
    key = _workspace_key(
        q_rows=q_rows,
        num_heads=num_heads,
        max_pages=page_capacity,
        page_size=page_size,
        device=device,
    )
    workspace = _WORKSPACE_CACHE.get(key)
    if workspace is not None:
        return workspace

    workspace = B12XAttentionWorkspace.for_fixed_capacity(
        mode="decode",
        device=device,
        dtype=torch.bfloat16,
        kv_dtype=torch.uint8,
        num_q_heads=1,
        indexer_num_q_heads=int(num_heads),
        head_dim=512,
        v_head_dim=512,
        topk=512,
        max_page_table_width=int(page_capacity),
        max_total_q=int(row_capacity),
        max_batch=int(row_capacity),
        max_paged_q_rows=int(row_capacity),
        max_kv_rows=0,
        page_size=int(page_size),
        use_cuda_graph=True,
    )
    _WORKSPACE_CACHE[key] = workspace
    _log_verbose(
        "allocated paged-indexer workspace "
        f"requested_rows={q_rows} capacity_rows={row_capacity} heads={num_heads} "
        f"pages={page_capacity} requested_pages={max_pages} page_size={page_size} "
        f"arena_bytes={getattr(workspace, 'shared_arena_nbytes', 0)}"
    )
    return workspace


def _graph_batch_sizes(server_args: Any) -> tuple[int, ...]:
    values: set[int] = set()
    raw = getattr(server_args, "cuda_graph_bs", None) if server_args is not None else None
    if raw is not None:
        if isinstance(raw, str):
            values.update(
                int(item) for item in raw.replace(";", ",").split(",") if item.strip()
            )
        else:
            try:
                values.update(int(item) for item in raw)
            except TypeError:
                pass
    max_bs = _max_batch_size(server_args)
    if max_bs is not None:
        values.add(int(max_bs))
    if not values:
        values.update((1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64))
    return tuple(sorted(bs for bs in values if bs > 0))


def _max_batch_size(server_args: Any) -> int | None:
    if server_args is None:
        return None
    for name in ("cuda_graph_max_bs", "max_running_requests", "max_num_seqs"):
        value = getattr(server_args, name, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def _configured_max_workspace_rows(server_args: Any) -> int:
    env_rows = _max_workspace_rows()
    if env_rows > 0:
        return env_rows
    prefill_rows = _configured_prefill_rows(server_args)
    if prefill_rows is not None:
        return prefill_rows
    graph_bs = _graph_batch_sizes(server_args)
    if graph_bs:
        return max(graph_bs)
    return 64


def _configured_max_pages(server_args: Any) -> int:
    env_pages = _max_workspace_pages()
    if env_pages > 0:
        return env_pages
    max_model_len = _env_context_length()
    if server_args is not None:
        for attr in ("context_length", "max_model_len"):
            value = getattr(server_args, attr, None)
            if value is None:
                continue
            try:
                max_model_len = int(value)
                break
            except (TypeError, ValueError):
                continue
    if max_model_len is not None:
        try:
            return max(
                1,
                (int(max_model_len) + _INDEXER_PAGE_SIZE - 1) // _INDEXER_PAGE_SIZE,
            )
        except (TypeError, ValueError):
            pass
    return 512


def _configured_num_heads(model_runner: Any) -> int:
    env_heads = _env_int("B12X_DSV4_COMPRESSED_INDEXER_HEADS", 0)
    if env_heads > 0:
        return env_heads

    model_config = getattr(model_runner, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    for name in ("num_attention_heads", "n_head", "n_heads"):
        value = getattr(hf_config, name, None)
        if value is not None:
            tp_size = getattr(model_runner, "tp_size", None)
            if tp_size is None:
                server_args = getattr(model_runner, "server_args", None)
                tp_size = getattr(server_args, "tp_size", None)
                if tp_size is None:
                    tp_size = getattr(server_args, "tensor_parallel_size", None)
            try:
                tp = max(1, int(tp_size or 1))
                return max(1, int(value) // tp)
            except (TypeError, ValueError):
                continue
    return 64


def _model_is_dsv4(model_runner: Any) -> bool:
    model = getattr(model_runner, "model", None)
    if "deepseekv4" in type(model).__name__.lower():
        return True
    model_config = getattr(model_runner, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    model_type = str(getattr(hf_config, "model_type", "")).lower()
    architectures = [str(x).lower() for x in getattr(hf_config, "architectures", [])]
    return "deepseek_v4" in model_type or any("deepseekv4" in x for x in architectures)


def _make_prewarm_k_cache(
    *,
    max_pages: int,
    page_size: int,
    device: torch.device,
) -> torch.Tensor:
    return torch.zeros((int(max_pages), int(page_size) * 132), dtype=torch.uint8, device=device)


def prewarm_dsv4_compressed_indexer_workspaces(
    *,
    device: torch.device | None = None,
    max_rows: int = 64,
    max_pages: int = 512,
    num_heads: int = 64,
    page_size: int = 64,
    row_counts: tuple[int, ...] | None = None,
    launch: bool | None = None,
) -> dict[str, Any]:
    """Allocate and optionally launch DSv4 compressed-indexer graph workspaces.

    The serving path must not discover a larger B12X paged-indexer workspace
    after live KV/SWA pools have consumed nearly all memory.  This function
    materializes the production capacity up front and, by default, runs the
    graph-bucket row counts once so host-launcher JIT work is also paid before
    traffic.
    """

    if not _workspace_enabled():
        return {"prewarmed": 0, "reason": "workspace_disabled", "workspaces": []}
    if device is None:
        if not torch.cuda.is_available():
            return {"prewarmed": 0, "reason": "cuda_unavailable", "workspaces": []}
        device = torch.device("cuda", torch.cuda.current_device())
    device = torch.device(device)
    max_rows = max(1, int(max_rows))
    max_pages = max(1, int(max_pages))
    num_heads = max(1, int(num_heads))
    page_size = max(1, int(page_size))
    global _WORKSPACE_MIN_ROWS, _WORKSPACE_MIN_PAGES
    _WORKSPACE_MIN_ROWS = max(_WORKSPACE_MIN_ROWS, max_rows)
    _WORKSPACE_MIN_PAGES = max(_WORKSPACE_MIN_PAGES, max_pages)

    workspace = _get_workspace(
        q_rows=max_rows,
        num_heads=num_heads,
        max_pages=max_pages,
        page_size=page_size,
        device=device,
    )

    if launch is None:
        launch = _truthy(
            os.environ.get("B12X_DSV4_COMPRESSED_INDEXER_PREWARM_LAUNCH"),
            default=True,
        )
    launched: list[int] = []
    if launch:
        from b12x.integration.nsa_indexer import (
            NSAIndexerPagedDecodeMetadata,
            get_paged_mqa_logits_metadata,
            sparse_nsa_index_decode_logits_paged,
            uses_paged_mqa_schedule_metadata,
        )

        width_tokens = int(max_pages) * int(page_size)
        q_storage = torch.zeros(
            (max_rows, num_heads, 128),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        weights_storage = torch.ones(
            (max_rows, num_heads),
            dtype=torch.float32,
            device=device,
        )
        page_table_storage = (
            torch.arange(max_pages, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(max_rows, -1)
            .contiguous()
        )
        k_cache = _make_prewarm_k_cache(
            max_pages=max_pages,
            page_size=page_size,
            device=device,
        )
        if row_counts is None:
            row_counts = (max_rows,)
        for rows in sorted({max(1, min(max_rows, int(rows))) for rows in row_counts}):
            seqlens = torch.full((rows,), width_tokens, dtype=torch.int32, device=device)
            schedule = None
            if uses_paged_mqa_schedule_metadata(q_rows=rows, max_pages=max_pages):
                schedule = get_paged_mqa_logits_metadata(seqlens, page_size)
            sparse_nsa_index_decode_logits_paged(
                q_fp8=q_storage[:rows],
                weights=weights_storage[:rows],
                index_k_cache=k_cache,
                metadata=NSAIndexerPagedDecodeMetadata(
                    real_page_table=page_table_storage[:rows],
                    cache_seqlens_int32=seqlens,
                    paged_mqa_schedule_metadata=schedule,
                ),
                page_size=page_size,
                contract_phantoms=workspace.get_paged_indexer_contract_phantoms(),
                workspace=workspace,
            )
            launched.append(rows)
        torch.cuda.synchronize(device)

    return {
        "prewarmed": 1,
        "workspaces": [
            {
                "device": str(device),
                "max_rows": max_rows,
                "max_pages": max_pages,
                "num_heads": num_heads,
                "page_size": page_size,
                "arena_bytes": int(getattr(workspace, "shared_arena_nbytes", 0)),
                "launched_rows": launched,
            }
        ],
    }


def _prewarm_from_model_runner(model_runner: Any) -> None:
    if not _prewarm_enabled():
        return
    if not _model_is_dsv4(model_runner):
        return

    server_args = getattr(model_runner, "server_args", None)
    max_rows = _configured_max_workspace_rows(server_args)
    max_pages = _configured_max_pages(server_args)
    num_heads = _configured_num_heads(model_runner)
    graph_rows = tuple(
        row for row in _graph_batch_sizes(server_args) if 0 < row <= max_rows
    )
    if max_rows not in graph_rows:
        graph_rows = tuple(sorted((*graph_rows, max_rows)))
    result = prewarm_dsv4_compressed_indexer_workspaces(
        max_rows=max_rows,
        max_pages=max_pages,
        num_heads=num_heads,
        page_size=64,
        row_counts=graph_rows,
    )
    if result.get("prewarmed", 0):
        sys.stderr.write(
            "[b12x/compressed_indexer] prewarm complete before CUDA graph capture "
            f"{result['workspaces']}\n"
        )


def _prewarm_current_device_once() -> bool:
    if not _prewarm_enabled() or not torch.cuda.is_available():
        return False
    device_index = torch.cuda.current_device()
    if device_index in _PREWARMED_DEVICES:
        return False

    max_rows = _configured_max_workspace_rows(None)
    max_pages = _configured_max_pages(None)
    num_heads = _configured_num_heads(None)
    graph_rows = tuple(row for row in _graph_batch_sizes(None) if 0 < row <= max_rows)
    if max_rows not in graph_rows:
        graph_rows = tuple(sorted((*graph_rows, max_rows)))

    result = prewarm_dsv4_compressed_indexer_workspaces(
        device=torch.device("cuda", device_index),
        max_rows=max_rows,
        max_pages=max_pages,
        num_heads=num_heads,
        page_size=64,
        row_counts=graph_rows,
    )
    _PREWARMED_DEVICES.add(device_index)
    if result.get("prewarmed", 0):
        sys.stderr.write(
            "[b12x/compressed_indexer] prewarm complete before graph capture "
            f"cuda:{device_index} {result['workspaces']}\n"
        )
    return bool(result.get("prewarmed", 0))


def _install_cuda_graph_prewarm_hook() -> bool:
    global _PREWARM_PATCHED
    if _PREWARM_PATCHED:
        return True
    try:
        from sglang.srt.distributed import parallel_state as ps
    except Exception as exc:  # pragma: no cover - import depends on SGLang env
        if _verbose():
            sys.stderr.write(
                f"[b12x/compressed_indexer] prewarm hook import skipped: {exc!r}\n"
            )
        return False

    current = ps.GroupCoordinator.graph_capture
    if getattr(current, "_b12x_compressed_indexer_prewarm_hook", False):
        _PREWARM_PATCHED = True
        return True

    original_graph_capture = current

    @contextmanager
    def graph_capture_with_compressed_indexer_prewarm(self: Any, *args: Any, **kwargs: Any):
        try:
            _prewarm_current_device_once()
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[b12x/compressed_indexer] prewarm failed: {exc!r}\n")
            if _truthy(
                os.environ.get("B12X_DSV4_COMPRESSED_INDEXER_PREWARM_STRICT"),
                default=True,
            ):
                raise
        with original_graph_capture(self, *args, **kwargs) as ctx:
            yield ctx

    graph_capture_with_compressed_indexer_prewarm.__wrapped__ = original_graph_capture  # type: ignore[attr-defined]
    graph_capture_with_compressed_indexer_prewarm._b12x_compressed_indexer_prewarm_hook = True  # type: ignore[attr-defined]
    ps.GroupCoordinator.graph_capture = graph_capture_with_compressed_indexer_prewarm
    _PREWARM_PATCHED = True
    return True


def _normalize_seq_lens(seq_lens: torch.Tensor) -> torch.Tensor:
    if seq_lens.ndim == 2 and seq_lens.shape[-1] == 1:
        seq_lens = seq_lens.squeeze(-1)
    if seq_lens.ndim != 1:
        raise ValueError(
            "seq_lens must be rank-1 or trailing-1 rank-2, got "
            f"{tuple(seq_lens.shape)}"
        )
    if seq_lens.dtype != torch.int32:
        seq_lens = seq_lens.to(torch.int32)
    if not seq_lens.is_contiguous():
        seq_lens = seq_lens.contiguous()
    return seq_lens


def _normalize_q(q_fp8: torch.Tensor) -> torch.Tensor:
    if q_fp8.ndim == 4:
        if q_fp8.shape[1] != 1:
            raise ValueError(
                f"q_fp8 next_n dimension must be 1, got {tuple(q_fp8.shape)}"
            )
        q_fp8 = q_fp8.squeeze(1)
    if q_fp8.ndim != 3:
        raise ValueError(
            f"q_fp8 must be rank-3 or rank-4 next_n=1, got {tuple(q_fp8.shape)}"
        )
    if not q_fp8.is_contiguous():
        q_fp8 = q_fp8.contiguous()
    return q_fp8


def _normalize_index_k_cache(kvcache_fp8: torch.Tensor) -> torch.Tensor:
    if kvcache_fp8.ndim == 2:
        return kvcache_fp8
    if kvcache_fp8.ndim == 4:
        page_count, block_kv, num_heads_kv, head_dim_with_sf = kvcache_fp8.shape
        if block_kv != 64 or num_heads_kv != 1 or head_dim_with_sf != 132:
            raise ValueError(
                "kvcache_fp8 must be page-major (pages, 64, 1, 132), got "
                f"{tuple(kvcache_fp8.shape)}"
            )
        return kvcache_fp8.reshape(page_count, block_kv * head_dim_with_sf)
    raise ValueError(
        f"kvcache_fp8 must be rank-2 or rank-4, got {tuple(kvcache_fp8.shape)}"
    )


def _normalize_page_table(page_table: torch.Tensor) -> torch.Tensor:
    if page_table.dtype != torch.int32:
        page_table = page_table.to(torch.int32)
    if not page_table.is_contiguous():
        page_table = page_table.contiguous()
    return page_table


def _b12x_fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kvcache_fp8: torch.Tensor,
    weight: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    deep_gemm_metadata: Any,
    max_seq_len: int,
    clean_logits: bool = True,
) -> torch.Tensor:
    del clean_logits
    from b12x.integration.nsa_indexer import (
        NSAIndexerPagedDecodeMetadata,
        sparse_nsa_index_decode_logits_paged,
    )

    q = _normalize_q(q_fp8)
    seqlens = _normalize_seq_lens(seq_lens)
    index_k_cache = _normalize_index_k_cache(kvcache_fp8)
    real_page_table = _normalize_page_table(page_table)
    schedule = deep_gemm_metadata if isinstance(deep_gemm_metadata, torch.Tensor) else None
    workspace = None
    contract_phantoms = None
    if _workspace_enabled():
        workspace = _get_workspace(
            q_rows=int(q.shape[0]),
            num_heads=int(q.shape[1]),
            max_pages=int(real_page_table.shape[1]),
            page_size=64,
            device=q.device,
        )
        contract_phantoms = workspace.get_paged_indexer_contract_phantoms()

    try:
        logits = sparse_nsa_index_decode_logits_paged(
            q_fp8=q,
            weights=weight,
            index_k_cache=index_k_cache,
            metadata=NSAIndexerPagedDecodeMetadata(
                real_page_table=real_page_table,
                cache_seqlens_int32=seqlens,
                paged_mqa_schedule_metadata=schedule,
            ),
            page_size=64,
            contract_phantoms=contract_phantoms,
            workspace=workspace,
        )
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(
            "[b12x/compressed_indexer] paged logits failure: "
            f"{type(exc).__name__}: {exc}; "
            f"q={_tensor_contract(q)} weights={_tensor_contract(weight)} "
            f"cache={_tensor_contract(index_k_cache)} "
            f"page_table={_tensor_contract(real_page_table)} "
            f"seq_lens={_tensor_contract(seqlens)} max_seq_len={max_seq_len} "
            f"workspace={workspace is not None}\n"
        )
        raise
    if logits.shape[1] == max_seq_len:
        _log_once(f"using B12X paged logits q={tuple(q.shape)} width={max_seq_len}")
        return logits
    if logits.shape[1] > max_seq_len:
        _log_once(f"using B12X paged logits q={tuple(q.shape)} width={max_seq_len}")
        return logits[:, :max_seq_len]

    padded = torch.full(
        (logits.shape[0], max_seq_len),
        float("-inf"),
        dtype=logits.dtype,
        device=logits.device,
    )
    padded[:, : logits.shape[1]].copy_(logits)
    _log_once(f"using B12X paged logits q={tuple(q.shape)} width={max_seq_len}")
    return padded


def _patch_metadata(metadata_module: Any) -> bool:
    cls = getattr(metadata_module, "PagedIndexerMetadata", None)
    if cls is None:
        return False
    original = getattr(cls, "__post_init__", None)
    if original is None or getattr(original, "_b12x_compressed_indexer_patched", False):
        return False

    def patched_post_init(self):
        if not _enabled():
            return original(self)

        torch_fallback = metadata_module.envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()
        metadata_module.envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.set(True)
        try:
            original(self)
        finally:
            metadata_module.envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.set(torch_fallback)

        from b12x.integration.nsa_indexer import get_paged_mqa_logits_metadata

        c4_seq_lens = _normalize_seq_lens(self.c4_seq_lens)
        self.deep_gemm_metadata = get_paged_mqa_logits_metadata(
            c4_seq_lens,
            self.c4_page_size,
        )

    patched_post_init.__wrapped__ = original  # type: ignore[attr-defined]
    patched_post_init._b12x_compressed_indexer_patched = True  # type: ignore[attr-defined]
    cls.__post_init__ = patched_post_init
    return True


def _wrap_logits_function(owner: Any, name: str) -> bool:
    original = getattr(owner, name, None)
    if original is None or getattr(original, "_b12x_compressed_indexer_patched", False):
        return False

    def wrapper(*args, **kwargs):
        if _enabled():
            q_rows = _q_rows_from_logits_call(args, kwargs)
            if _rows_exceed_workspace_limit(q_rows):
                _log_row_limit_fallback(q_rows)
                return original(*args, **kwargs)
            return _b12x_fp8_paged_mqa_logits(*args, **kwargs)
        return original(*args, **kwargs)

    wrapper.__wrapped__ = original  # type: ignore[attr-defined]
    wrapper._b12x_compressed_indexer_patched = True  # type: ignore[attr-defined]
    setattr(owner, name, wrapper)
    return True


def _patch_dsv4_indexer(indexer_module: Any) -> bool:
    return _wrap_logits_function(indexer_module, "fp8_paged_mqa_logits_torch")


def _patch_tilelang_indexer(tilelang_module: Any) -> bool:
    return _wrap_logits_function(tilelang_module, "tilelang_fp8_paged_mqa_logits")


def apply_dsv4_compressed_indexer_patch() -> bool:
    """Install the env-gated compressed C4-indexer replacement."""

    global _APPLIED
    if _APPLIED:
        return True

    patched = False
    try:
        from sglang.srt.layers.attention.dsv4 import metadata as metadata_module

        patched = _patch_metadata(metadata_module) or patched
    except Exception as exc:  # noqa: BLE001
        if _verbose():
            sys.stderr.write(
                f"[b12x/compressed_indexer] metadata patch skipped: {exc!r}\n"
            )

    try:
        from sglang.srt.layers.attention.dsv4 import indexer as indexer_module

        patched = _patch_dsv4_indexer(indexer_module) or patched
    except Exception as exc:  # noqa: BLE001
        if _verbose():
            sys.stderr.write(
                f"[b12x/compressed_indexer] indexer patch skipped: {exc!r}\n"
            )

    try:
        from sglang.srt.layers.attention.dsv4 import tilelang_kernel as tilelang_module

        patched = _patch_tilelang_indexer(tilelang_module) or patched
    except Exception as exc:  # noqa: BLE001
        if _verbose():
            sys.stderr.write(
                f"[b12x/compressed_indexer] tilelang patch skipped: {exc!r}\n"
            )

    if _prewarm_enabled():
        patched = _install_cuda_graph_prewarm_hook() or patched

    _APPLIED = patched
    return patched


__all__ = [
    "apply_dsv4_compressed_indexer_patch",
    "prewarm_dsv4_compressed_indexer_workspaces",
]
