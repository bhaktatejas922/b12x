"""DSv4 sparse MLA decode API.

This is intentionally separate from ``api.py`` because the existing b12x MLA
path is hard-coded for a 576/656 packed-cache contract. DSv4-Flash decode uses
q head dim 512 and packed KV width 584, so mixing the two contracts behind one
trait selector makes failures hard to diagnose.
"""

from __future__ import annotations

import torch

from .kernel_dsv4 import run_sparse_mla_kernel, supports_sparse_mla_kernel
from .reference_dsv4 import sparse_mla_reference

_LN2 = 0.6931471805599453


def sparse_mla_decode_forward_dsv4(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor | None,
    sm_scale: float,
    v_head_dim: int,
    extra_kv_cache: torch.Tensor | None = None,
    extra_page_table_1: torch.Tensor | None = None,
    extra_active_token_counts: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    return_lse: bool = False,
    force_reference: bool = False,
    qk_bf16: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run DSv4 sparse MLA decode for the exact 512/584 packed-cache contract."""
    if q_all.ndim != 3:
        raise ValueError(f"q_all must be rank-3, got {tuple(q_all.shape)}")
    if kv_cache.ndim not in (2, 4):
        raise ValueError(
            "kv_cache must be the raw page arena or SGLang's cosmetic "
            f"(pages, page_block, 1, 584) view, got {tuple(kv_cache.shape)}"
        )
    if page_table_1.ndim != 2:
        raise ValueError(f"page_table_1 must be rank-2, got {tuple(page_table_1.shape)}")
    if active_token_counts is None:
        active_token_counts = torch.full(
            (q_all.shape[0],),
            int(page_table_1.shape[1]),
            dtype=torch.int32,
            device=q_all.device,
        )
    if active_token_counts.dtype != torch.int32:
        active_token_counts = active_token_counts.to(torch.int32)

    output = torch.empty(
        (q_all.shape[0], q_all.shape[1], int(v_head_dim)),
        dtype=q_all.dtype,
        device=q_all.device,
    )
    kernel_supported = (
        extra_kv_cache is None
        and extra_page_table_1 is None
        and extra_active_token_counts is None
    )
    if kernel_supported and not force_reference and supports_sparse_mla_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        v_head_dim=int(v_head_dim),
    ):
        lse_log2 = torch.empty(
            (q_all.shape[0], q_all.shape[1]),
            dtype=torch.float32,
            device=q_all.device,
        )
        run_sparse_mla_kernel(
            q_all=q_all,
            kv_cache=kv_cache,
            page_table_1=page_table_1,
            active_token_counts=active_token_counts,
            sm_scale=float(sm_scale),
            output=output,
            lse_output=lse_log2,
            qk_bf16=bool(qk_bf16),
        )
        lse = lse_log2 * _LN2
        if attn_sink is not None:
            sink = attn_sink[: q_all.shape[1]].to(torch.float32).unsqueeze(0)
            sink_scale = torch.sigmoid(lse - sink).to(output.dtype)
            output.mul_(sink_scale.unsqueeze(-1))
            lse = torch.logaddexp(lse, sink)
        if return_lse:
            return output, lse
        return output

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "DSv4 sparse MLA fell back to reference during CUDA graph capture; "
            "the 512/584 CuTe kernel did not accept this shape."
        )
    return sparse_mla_reference(
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        active_token_counts=active_token_counts,
        sm_scale=float(sm_scale),
        v_head_dim=int(v_head_dim),
        extra_kv_cache=extra_kv_cache,
        extra_page_table_1=extra_page_table_1,
        extra_active_token_counts=extra_active_token_counts,
        attn_sink=attn_sink,
        return_lse=return_lse,
    )


__all__ = ["sparse_mla_decode_forward_dsv4"]
