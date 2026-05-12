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
from typing import Any

import torch


_APPLIED = False
_LOGGED_HIT = False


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
    )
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

    _APPLIED = patched
    return patched


__all__ = ["apply_dsv4_compressed_indexer_patch"]
