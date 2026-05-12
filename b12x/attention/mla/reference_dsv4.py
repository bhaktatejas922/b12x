"""DSv4 sparse MLA reference for the live 512/584 MODEL1 cache contract.

DeepSeek-V4-Flash does not use b12x's GLM/DSv3 row-interleaved 656-byte MLA
cache.  SGLang passes a cosmetic ``(pages, page_block, 1, 584)`` view over a
page-major arena:

    [page_block * 576 bytes of FP8 NoPE + BF16 RoPE]
    [page_block *   8 bytes of UE8M0 scales]

The 584-byte row view is not a true per-token layout.  A correct kernel must
use the page stride plus the page-local token index, exactly like the existing
SM120 CUDA kernel.
"""

from __future__ import annotations

import torch


_FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_FP8_E4M3_MIN = float(torch.finfo(torch.float8_e4m3fn).min)

_MLA_NOPE_DIM = 448
_MLA_ROPE_DIM = 64
_MLA_HEAD_DIM = _MLA_NOPE_DIM + _MLA_ROPE_DIM
_MLA_V_HEAD_DIM = _MLA_HEAD_DIM
_MLA_QUANT_TILE = 64
_MLA_GROUP_SIZE = _MLA_QUANT_TILE
_MLA_ACTIVE_SCALES = _MLA_NOPE_DIM // _MLA_QUANT_TILE
_MLA_SCALE_SLOTS = 8
_MLA_NOPE_BYTES = _MLA_NOPE_DIM
_MLA_ROPE_BYTES = _MLA_ROPE_DIM * 2
_MLA_NOPE_ROPE_BYTES = _MLA_NOPE_BYTES + _MLA_ROPE_BYTES
_MLA_PACKED_DIM = _MLA_NOPE_ROPE_BYTES + _MLA_SCALE_SLOTS


def _ue8m0_to_scale(scale_u8: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)


def _scale_to_ue8m0(scale: torch.Tensor) -> torch.Tensor:
    exponent = torch.ceil(torch.log2(scale)).clamp(-127, 128) + 127
    return exponent.to(torch.uint8)


def pack_mla_kv_pages_reference(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    *,
    page_block: int = 256,
) -> torch.Tensor:
    """Pack dense K tensors into DSv4's raw page-major byte arena.

    Returns ``uint8[pages, page_block * 584]``.  Callers that need SGLang's
    cosmetic shape can view the result as ``(pages, page_block, 1, 584)``.
    """

    if k_nope.ndim != 2 or k_nope.shape[-1] != _MLA_NOPE_DIM:
        raise ValueError(f"k_nope must be (tokens, {_MLA_NOPE_DIM}), got {tuple(k_nope.shape)}")
    if k_rope.ndim != 2 or k_rope.shape[-1] != _MLA_ROPE_DIM:
        raise ValueError(f"k_rope must be (tokens, {_MLA_ROPE_DIM}), got {tuple(k_rope.shape)}")
    if k_nope.shape[0] != k_rope.shape[0]:
        raise ValueError("k_nope and k_rope must have the same token count")
    if page_block <= 0:
        raise ValueError(f"page_block must be positive, got {page_block}")

    num_tokens = int(k_nope.shape[0])
    pages = (num_tokens + page_block - 1) // page_block
    padded_tokens = pages * page_block

    nope = torch.zeros((padded_tokens, _MLA_NOPE_DIM), dtype=k_nope.dtype, device=k_nope.device)
    rope = torch.zeros((padded_tokens, _MLA_ROPE_DIM), dtype=k_rope.dtype, device=k_rope.device)
    nope[:num_tokens] = k_nope
    rope[:num_tokens] = k_rope

    quant_groups: list[torch.Tensor] = []
    scale_slots = torch.zeros(
        (padded_tokens, _MLA_SCALE_SLOTS),
        dtype=torch.uint8,
        device=k_nope.device,
    )
    for group in range(_MLA_ACTIVE_SCALES):
        start = group * _MLA_QUANT_TILE
        block = nope[:, start : start + _MLA_QUANT_TILE].to(torch.float32)
        scale = block.abs().amax(dim=1) / _FP8_E4M3_MAX
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        scale = torch.pow(2.0, torch.ceil(torch.log2(scale)))
        scale_slots[:, group] = _scale_to_ue8m0(scale)
        quant = (block / scale.unsqueeze(1)).clamp(_FP8_E4M3_MIN, _FP8_E4M3_MAX)
        quant_groups.append(quant.to(torch.float8_e4m3fn).view(torch.uint8))

    nope_bytes = torch.cat(quant_groups, dim=1).reshape(pages, page_block, _MLA_NOPE_BYTES)
    rope_bytes = rope.view(torch.uint8).reshape(pages, page_block, _MLA_ROPE_BYTES)
    nope_rope = torch.cat([nope_bytes, rope_bytes], dim=-1).reshape(
        pages, page_block * _MLA_NOPE_ROPE_BYTES
    )
    scales = scale_slots.reshape(pages, page_block * _MLA_SCALE_SLOTS)
    return torch.cat([nope_rope, scales], dim=-1).contiguous()


def _raw_pages_from_cache(kv_cache: torch.Tensor) -> tuple[torch.Tensor, int]:
    if kv_cache.ndim == 4:
        if kv_cache.shape[2] != 1 or kv_cache.shape[3] != _MLA_PACKED_DIM:
            raise ValueError(
                "kv_cache must be (pages, page_block, 1, 584), "
                f"got {tuple(kv_cache.shape)}"
            )
        page_block = int(kv_cache.shape[1])
        return kv_cache.view(torch.uint8).reshape(kv_cache.shape[0], -1).contiguous(), page_block
    if kv_cache.ndim == 2:
        if kv_cache.shape[1] % _MLA_PACKED_DIM != 0:
            raise ValueError(
                f"raw page byte width must be divisible by {_MLA_PACKED_DIM}, "
                f"got {kv_cache.shape[1]}"
            )
        page_block = int(kv_cache.shape[1] // _MLA_PACKED_DIM)
        return kv_cache.view(torch.uint8).contiguous(), page_block
    raise ValueError(
        "DSv4 kv_cache must be the raw page arena or SGLang's cosmetic 4-D view, "
        f"got rank {kv_cache.ndim}"
    )


def unpack_mla_kv_pages_reference(kv_cache: torch.Tensor) -> torch.Tensor:
    """Unpack DSv4 page-major KV bytes into dense BF16 ``[tokens, 512]``."""

    pages, page_block = _raw_pages_from_cache(kv_cache)
    num_pages = int(pages.shape[0])
    nope_rope_width = page_block * _MLA_NOPE_ROPE_BYTES
    scale_width = page_block * _MLA_SCALE_SLOTS
    if pages.shape[1] < nope_rope_width + scale_width:
        raise ValueError(
            f"page width {pages.shape[1]} is too small for page_block={page_block}"
        )

    total_tokens = num_pages * page_block
    nope_rope = pages[:, :nope_rope_width].reshape(total_tokens, _MLA_NOPE_ROPE_BYTES)
    scale_u8 = pages[:, nope_rope_width : nope_rope_width + scale_width].reshape(
        total_tokens, _MLA_SCALE_SLOTS
    )

    nope_fp8 = nope_rope[:, :_MLA_NOPE_BYTES].contiguous().view(torch.float8_e4m3fn)
    rope = nope_rope[:, _MLA_NOPE_BYTES:].contiguous().view(torch.bfloat16)
    rope = rope.reshape(total_tokens, _MLA_ROPE_DIM)

    scales = _ue8m0_to_scale(scale_u8[:, :_MLA_ACTIVE_SCALES]).reshape(
        total_tokens, _MLA_ACTIVE_SCALES
    )
    nope = nope_fp8.reshape(total_tokens, _MLA_ACTIVE_SCALES, _MLA_QUANT_TILE).to(torch.float32)
    nope = (nope * scales.unsqueeze(-1)).reshape(total_tokens, _MLA_NOPE_DIM)
    return torch.cat([nope.to(torch.bfloat16), rope], dim=-1).contiguous()


def sparse_mla_reference(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor | None = None,
    sm_scale: float,
    v_head_dim: int,
    extra_kv_cache: torch.Tensor | None = None,
    extra_page_table_1: torch.Tensor | None = None,
    extra_active_token_counts: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor:
    """Reference sparse decode for DSv4's page-major packed cache.

    The production DSv4 sparse decode path attends over the main sparse tier,
    an optional extra tier, and an optional per-head attention sink using one
    softmax normalizer.  This reference keeps that contract explicit for tests
    and for validating any kernel implementation.
    """

    if q_all.ndim != 3 or q_all.shape[-1] != _MLA_HEAD_DIM:
        raise ValueError(f"q_all must be (rows, heads, 512), got {tuple(q_all.shape)}")
    if int(v_head_dim) != _MLA_V_HEAD_DIM:
        raise ValueError(f"DSv4 sparse MLA expects v_head_dim=512, got {v_head_dim}")
    kv = unpack_mla_kv_pages_reference(kv_cache).to(torch.float32)
    extra_kv = None
    if extra_kv_cache is not None:
        if extra_page_table_1 is None:
            raise ValueError("extra_page_table_1 is required when extra_kv_cache is provided")
        extra_kv = unpack_mla_kv_pages_reference(extra_kv_cache).to(torch.float32)
    return _sparse_attention_reference(
        q_all=q_all,
        k_all=kv,
        v_all=kv[:, :v_head_dim],
        page_table_1=page_table_1,
        active_token_counts=active_token_counts,
        sm_scale=sm_scale,
        extra_k_all=extra_kv,
        extra_v_all=None if extra_kv is None else extra_kv[:, :v_head_dim],
        extra_page_table_1=extra_page_table_1,
        extra_active_token_counts=extra_active_token_counts,
        attn_sink=attn_sink,
        return_lse=return_lse,
    )


def _sparse_attention_reference(
    *,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor | None = None,
    sm_scale: float,
    extra_k_all: torch.Tensor | None = None,
    extra_v_all: torch.Tensor | None = None,
    extra_page_table_1: torch.Tensor | None = None,
    extra_active_token_counts: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if page_table_1.ndim != 2:
        raise ValueError(f"page_table_1 must be rank-2, got {tuple(page_table_1.shape)}")
    if page_table_1.shape[0] != q_all.shape[0]:
        raise ValueError(
            f"page_table_1 rows {page_table_1.shape[0]} do not match q rows {q_all.shape[0]}"
        )
    if active_token_counts is not None:
        if active_token_counts.ndim != 1 or active_token_counts.shape[0] != q_all.shape[0]:
            raise ValueError(
                "active_token_counts must be rank-1 with one entry per query row, "
                f"got {tuple(active_token_counts.shape)}"
            )
    if (extra_k_all is None) != (extra_v_all is None):
        raise ValueError("extra_k_all and extra_v_all must be provided together")
    if extra_k_all is not None and extra_page_table_1 is None:
        raise ValueError("extra_page_table_1 is required when extra_k_all is provided")
    if extra_page_table_1 is not None:
        if extra_page_table_1.ndim != 2 or extra_page_table_1.shape[0] != q_all.shape[0]:
            raise ValueError(
                "extra_page_table_1 must be rank-2 with one row per query row, "
                f"got {tuple(extra_page_table_1.shape)}"
            )
    if extra_active_token_counts is not None:
        if (
            extra_active_token_counts.ndim != 1
            or extra_active_token_counts.shape[0] != q_all.shape[0]
        ):
            raise ValueError(
                "extra_active_token_counts must be rank-1 with one entry per query row, "
                f"got {tuple(extra_active_token_counts.shape)}"
            )
    if attn_sink is not None:
        if attn_sink.ndim != 1 or attn_sink.shape[0] != q_all.shape[1]:
            raise ValueError(
                "attn_sink must be rank-1 with one entry per query head, "
                f"got {tuple(attn_sink.shape)}"
            )

    out = torch.zeros(
        (q_all.shape[0], q_all.shape[1], v_all.shape[1]),
        dtype=torch.float32,
        device=q_all.device,
    )
    lse_out = torch.empty((q_all.shape[0], q_all.shape[1]), dtype=torch.float32, device=q_all.device)
    q_all_f = q_all.to(torch.float32)
    num_kv = k_all.shape[0]

    for row in range(q_all.shape[0]):
        valid = _valid_indices_for_row(
            page_table_1,
            active_token_counts,
            row,
            num_kv,
        )
        k_parts = []
        v_parts = []
        if valid.numel() > 0:
            k_parts.append(k_all.index_select(0, valid.to(torch.long)))
            v_parts.append(v_all.index_select(0, valid.to(torch.long)))
        if extra_k_all is not None and extra_v_all is not None and extra_page_table_1 is not None:
            extra_valid = _valid_indices_for_row(
                extra_page_table_1,
                extra_active_token_counts,
                row,
                extra_k_all.shape[0],
            )
            if extra_valid.numel() > 0:
                extra_valid = extra_valid.to(torch.long)
                k_parts.append(extra_k_all.index_select(0, extra_valid))
                v_parts.append(extra_v_all.index_select(0, extra_valid))

        q_row = q_all_f[row]
        if not k_parts:
            if attn_sink is None:
                out[row].zero_()
                lse_out[row].fill_(float("-inf"))
            else:
                out[row].zero_()
                lse_out[row] = attn_sink.to(torch.float32)
            continue

        k_sel = torch.cat(k_parts, dim=0)
        v_sel = torch.cat(v_parts, dim=0)
        scores = torch.matmul(q_row, k_sel.transpose(0, 1)) * float(sm_scale)
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        row_out = torch.matmul(probs, v_sel)
        if attn_sink is not None:
            sink = attn_sink.to(torch.float32)
            sink_scale = 1.0 / (1.0 + torch.exp(sink - lse))
            row_out = row_out * sink_scale.unsqueeze(-1)
            max_lse = torch.maximum(lse, sink)
            lse = max_lse + torch.log(torch.exp(lse - max_lse) + torch.exp(sink - max_lse))
        out[row] = row_out
        lse_out[row] = lse

    out_bf16 = out.to(q_all.dtype)
    if return_lse:
        return out_bf16, lse_out
    return out_bf16


def _valid_indices_for_row(
    page_table: torch.Tensor,
    active_token_counts: torch.Tensor | None,
    row: int,
    num_kv: int,
) -> torch.Tensor:
    valid = page_table[row]
    if active_token_counts is not None:
        token_end = int(active_token_counts[row].item())
        token_end = max(0, min(token_end, valid.shape[0]))
        valid = valid[:token_end]
    return valid[(valid >= 0) & (valid < num_kv)]


__all__ = [
    "_MLA_HEAD_DIM",
    "_MLA_GROUP_SIZE",
    "_MLA_NOPE_DIM",
    "_MLA_PACKED_DIM",
    "_MLA_QUANT_TILE",
    "_MLA_ROPE_DIM",
    "_MLA_SCALE_SLOTS",
    "_MLA_V_HEAD_DIM",
    "pack_mla_kv_pages_reference",
    "sparse_mla_reference",
    "unpack_mla_kv_pages_reference",
]
