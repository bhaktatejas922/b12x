"""Fused DSv4 sparse MLA two-tier output merge.

The main/extra sparse MLA wrapper receives two normalized attention outputs
and their per-row/head LSE values.  The mathematical merge is elementwise, but
the naive PyTorch expression launches several kernels and materializes weight
tensors over a very large ``[rows, heads, 512]`` output.  This Triton kernel
does the stable logaddexp, weighted output merge, optional attention-sink
scaling, and final LSE write in one pass on the caller's current stream.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_two_tier_kernel(
    out_ptr,
    extra_ptr,
    lse_ptr,
    extra_lse_ptr,
    sink_ptr,
    n_elements: tl.constexpr,
    dim: tl.constexpr,
    heads: tl.constexpr,
    has_sink: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < n_elements
    scalar_idx = offsets // dim
    head_idx = scalar_idx % heads

    neg_inf = -float("inf")
    main_lse = tl.load(lse_ptr + scalar_idx, mask=mask, other=neg_inf)
    extra_lse = tl.load(extra_lse_ptr + scalar_idx, mask=mask, other=neg_inf)
    max_lse = tl.maximum(main_lse, extra_lse)
    has_tokens = max_lse != neg_inf
    merged_lse = tl.where(
        has_tokens,
        max_lse + tl.log(tl.exp(main_lse - max_lse) + tl.exp(extra_lse - max_lse)),
        neg_inf,
    )
    main_w = tl.where(has_tokens, tl.exp(main_lse - merged_lse), 0.0)
    extra_w = tl.where(has_tokens, tl.exp(extra_lse - merged_lse), 0.0)

    merged_out = (
        tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * main_w
        + tl.load(extra_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * extra_w
    )

    final_lse = merged_lse
    if has_sink:
        sink = tl.load(sink_ptr + head_idx, mask=mask, other=0.0)
        sink_scale = 1.0 / (1.0 + tl.exp(sink - merged_lse))
        merged_out *= sink_scale
        final_max = tl.maximum(merged_lse, sink)
        final_lse = final_max + tl.log(tl.exp(merged_lse - final_max) + tl.exp(sink - final_max))

    tl.store(out_ptr + offsets, merged_out, mask=mask)
    tl.store(lse_ptr + scalar_idx, final_lse, mask=mask & ((offsets % dim) == 0))


def merge_two_tier_outputs_fused_inplace(
    *,
    out: torch.Tensor,
    extra_out: torch.Tensor,
    lse: torch.Tensor,
    extra_lse: torch.Tensor,
    attn_sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge ``extra_out`` into ``out`` and update ``lse`` in place.

    ``out`` and ``extra_out`` must be contiguous ``[rows, heads, dim]`` tensors;
    ``lse`` and ``extra_lse`` must be contiguous ``[rows, heads]`` float32
    tensors.  ``attn_sink``, when provided, is the DSv4 per-head sink vector.
    """

    if out.ndim != 3 or extra_out.shape != out.shape:
        raise ValueError(
            "out and extra_out must be matching rank-3 tensors; "
            f"got {tuple(out.shape)} and {tuple(extra_out.shape)}"
        )
    if lse.shape != out.shape[:2] or extra_lse.shape != out.shape[:2]:
        raise ValueError(
            "lse and extra_lse must be [rows, heads]; "
            f"got {tuple(lse.shape)}, {tuple(extra_lse.shape)}, out={tuple(out.shape)}"
        )
    if out.device.type != "cuda" or extra_out.device != out.device or lse.device != out.device:
        raise ValueError("all tensors must be on the same CUDA device")
    if out.dtype != extra_out.dtype:
        raise ValueError("out and extra_out must have the same dtype")
    if lse.dtype != torch.float32 or extra_lse.dtype != torch.float32:
        raise ValueError("lse and extra_lse must be float32")
    if not (out.is_contiguous() and extra_out.is_contiguous() and lse.is_contiguous() and extra_lse.is_contiguous()):
        raise ValueError("out, extra_out, lse, and extra_lse must be contiguous")
    if attn_sink is not None:
        if attn_sink.device != out.device or attn_sink.dtype != torch.float32:
            raise ValueError("attn_sink must be float32 on the same CUDA device")
        if attn_sink.numel() < out.shape[1]:
            raise ValueError(
                f"attn_sink must have at least {out.shape[1]} entries, got {attn_sink.numel()}"
            )

    rows, heads, dim = (int(out.shape[0]), int(out.shape[1]), int(out.shape[2]))
    n_elements = rows * heads * dim
    block = 4096
    sink_arg = attn_sink if attn_sink is not None else lse
    _merge_two_tier_kernel[(triton.cdiv(n_elements, block),)](
        out,
        extra_out,
        lse,
        extra_lse,
        sink_arg,
        n_elements,
        dim,
        heads,
        has_sink=attn_sink is not None,
        block=block,
        num_warps=4,
    )
    return out, lse


@triton.jit
def _merge_four_tier_log2_kernel(
    out0_ptr,
    out1_ptr,
    out2_ptr,
    out3_ptr,
    lse0_log2_ptr,
    lse1_log2_ptr,
    lse2_log2_ptr,
    lse3_log2_ptr,
    sink_ptr,
    final_out_ptr,
    final_lse_ptr,
    n_elements: tl.constexpr,
    dim: tl.constexpr,
    heads: tl.constexpr,
    has_sink: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < n_elements
    scalar_idx = offsets // dim
    head_idx = scalar_idx % heads

    neg_inf = -float("inf")
    l0 = tl.load(lse0_log2_ptr + scalar_idx, mask=mask, other=neg_inf)
    l1 = tl.load(lse1_log2_ptr + scalar_idx, mask=mask, other=neg_inf)
    l2 = tl.load(lse2_log2_ptr + scalar_idx, mask=mask, other=neg_inf)
    l3 = tl.load(lse3_log2_ptr + scalar_idx, mask=mask, other=neg_inf)
    max_l = tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3))
    has_tokens = max_l != neg_inf
    sum_exp = (
        tl.exp2(l0 - max_l)
        + tl.exp2(l1 - max_l)
        + tl.exp2(l2 - max_l)
        + tl.exp2(l3 - max_l)
    )
    merged_log2 = tl.where(has_tokens, max_l + tl.log2(sum_exp), neg_inf)

    w0 = tl.where(has_tokens, tl.exp2(l0 - merged_log2), 0.0)
    w1 = tl.where(has_tokens, tl.exp2(l1 - merged_log2), 0.0)
    w2 = tl.where(has_tokens, tl.exp2(l2 - merged_log2), 0.0)
    w3 = tl.where(has_tokens, tl.exp2(l3 - merged_log2), 0.0)
    merged_out = (
        tl.load(out0_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * w0
        + tl.load(out1_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * w1
        + tl.load(out2_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * w2
        + tl.load(out3_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * w3
    )

    ln2 = 0.6931471805599453
    merged_lse = merged_log2 * ln2
    final_lse = merged_lse
    if has_sink:
        sink = tl.load(sink_ptr + head_idx, mask=mask, other=0.0)
        sink_scale = 1.0 / (1.0 + tl.exp(sink - merged_lse))
        merged_out *= sink_scale
        final_max = tl.maximum(merged_lse, sink)
        final_lse = final_max + tl.log(tl.exp(merged_lse - final_max) + tl.exp(sink - final_max))

    tl.store(final_out_ptr + offsets, merged_out, mask=mask)
    tl.store(final_lse_ptr + scalar_idx, final_lse, mask=mask & ((offsets % dim) == 0))


def merge_four_tier_outputs_log2(
    *,
    out0: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor,
    out3: torch.Tensor,
    lse0_log2: torch.Tensor,
    lse1_log2: torch.Tensor,
    lse2_log2: torch.Tensor,
    lse3_log2: torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor,
    attn_sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge four normalized sparse-MLA tier outputs in one log2-domain pass.

    The b12x sparse MLA kernels produce per-row/head LSE in log2 units.  This
    kernel consumes those values directly, avoiding per-tier base conversion and
    the repeated full-output reads/writes from chaining two-tier merges.
    ``lse_output`` is written in natural-log units to match the public DSv4 API.
    """

    tensors = (out0, out1, out2, out3)
    if any(t.ndim != 3 for t in tensors):
        raise ValueError("all tier outputs must be rank-3 [rows, heads, dim] tensors")
    if any(t.shape != out0.shape for t in tensors):
        raise ValueError("all tier outputs must have identical shape")
    if any(t.device != out0.device for t in tensors):
        raise ValueError("all tier outputs must be on the same device")
    if any(t.dtype != out0.dtype for t in tensors):
        raise ValueError("all tier outputs must have identical dtype")
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError("all tier outputs must be contiguous")
    rows, heads, dim = map(int, out0.shape)
    lses = (lse0_log2, lse1_log2, lse2_log2, lse3_log2)
    if any(t.shape != (rows, heads) or t.dtype != torch.float32 for t in lses):
        raise ValueError("all LSE tensors must be float32[rows, heads]")
    if any(t.device != out0.device or not t.is_contiguous() for t in lses):
        raise ValueError("all LSE tensors must be contiguous on the same device as outputs")
    if output.shape != out0.shape or output.dtype != out0.dtype or output.device != out0.device:
        raise ValueError("output must match tier output shape, dtype, and device")
    if lse_output.shape != (rows, heads) or lse_output.dtype != torch.float32 or lse_output.device != out0.device:
        raise ValueError("lse_output must be float32[rows, heads] on the output device")
    if not output.is_contiguous() or not lse_output.is_contiguous():
        raise ValueError("output and lse_output must be contiguous")
    if attn_sink is not None:
        if attn_sink.device != out0.device or attn_sink.dtype != torch.float32:
            raise ValueError("attn_sink must be float32 on the output device")
        if attn_sink.numel() < heads:
            raise ValueError(f"attn_sink must have at least {heads} entries, got {attn_sink.numel()}")

    n_elements = rows * heads * dim
    block = 4096
    sink_arg = attn_sink if attn_sink is not None else lse_output
    _merge_four_tier_log2_kernel[(triton.cdiv(n_elements, block),)](
        out0,
        out1,
        out2,
        out3,
        lse0_log2,
        lse1_log2,
        lse2_log2,
        lse3_log2,
        sink_arg,
        output,
        lse_output,
        n_elements,
        dim,
        heads,
        has_sink=attn_sink is not None,
        block=block,
        num_warps=4,
    )
    return output, lse_output


@triton.jit
def _merge_three_tier_log2_kernel(
    out0_ptr,
    out1_ptr,
    out2_ptr,
    lse0_log2_ptr,
    lse1_log2_ptr,
    lse2_log2_ptr,
    sink_ptr,
    final_out_ptr,
    final_lse_ptr,
    n_elements: tl.constexpr,
    dim: tl.constexpr,
    heads: tl.constexpr,
    has_sink: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < n_elements
    scalar_idx = offsets // dim
    head_idx = scalar_idx % heads

    neg_inf = -float("inf")
    l0 = tl.load(lse0_log2_ptr + scalar_idx, mask=mask, other=neg_inf)
    l1 = tl.load(lse1_log2_ptr + scalar_idx, mask=mask, other=neg_inf)
    l2 = tl.load(lse2_log2_ptr + scalar_idx, mask=mask, other=neg_inf)
    max_l = tl.maximum(tl.maximum(l0, l1), l2)
    has_tokens = max_l != neg_inf
    sum_exp = tl.exp2(l0 - max_l) + tl.exp2(l1 - max_l) + tl.exp2(l2 - max_l)
    merged_log2 = tl.where(has_tokens, max_l + tl.log2(sum_exp), neg_inf)
    w0 = tl.where(has_tokens, tl.exp2(l0 - merged_log2), 0.0)
    w1 = tl.where(has_tokens, tl.exp2(l1 - merged_log2), 0.0)
    w2 = tl.where(has_tokens, tl.exp2(l2 - merged_log2), 0.0)
    merged_out = (
        tl.load(out0_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * w0
        + tl.load(out1_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * w1
        + tl.load(out2_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * w2
    )

    ln2 = 0.6931471805599453
    merged_lse = merged_log2 * ln2
    final_lse = merged_lse
    if has_sink:
        sink = tl.load(sink_ptr + head_idx, mask=mask, other=0.0)
        sink_scale = 1.0 / (1.0 + tl.exp(sink - merged_lse))
        merged_out *= sink_scale
        final_max = tl.maximum(merged_lse, sink)
        final_lse = final_max + tl.log(tl.exp(merged_lse - final_max) + tl.exp(sink - final_max))

    tl.store(final_out_ptr + offsets, merged_out, mask=mask)
    tl.store(final_lse_ptr + scalar_idx, final_lse, mask=mask & ((offsets % dim) == 0))


def merge_three_tier_outputs_log2(
    *,
    out0: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor,
    lse0_log2: torch.Tensor,
    lse1_log2: torch.Tensor,
    lse2_log2: torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor,
    attn_sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge three normalized sparse-MLA outputs with log2-domain LSE inputs."""

    tensors = (out0, out1, out2)
    if any(t.ndim != 3 for t in tensors):
        raise ValueError("all tier outputs must be rank-3 [rows, heads, dim] tensors")
    if any(t.shape != out0.shape for t in tensors):
        raise ValueError("all tier outputs must have identical shape")
    if any(t.device != out0.device for t in tensors):
        raise ValueError("all tier outputs must be on the same device")
    if any(t.dtype != out0.dtype for t in tensors):
        raise ValueError("all tier outputs must have identical dtype")
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError("all tier outputs must be contiguous")
    rows, heads, dim = map(int, out0.shape)
    lses = (lse0_log2, lse1_log2, lse2_log2)
    if any(t.shape != (rows, heads) or t.dtype != torch.float32 for t in lses):
        raise ValueError("all LSE tensors must be float32[rows, heads]")
    if any(t.device != out0.device or not t.is_contiguous() for t in lses):
        raise ValueError("all LSE tensors must be contiguous on the same device as outputs")
    if output.shape != out0.shape or output.dtype != out0.dtype or output.device != out0.device:
        raise ValueError("output must match tier output shape, dtype, and device")
    if lse_output.shape != (rows, heads) or lse_output.dtype != torch.float32 or lse_output.device != out0.device:
        raise ValueError("lse_output must be float32[rows, heads] on the output device")
    if not output.is_contiguous() or not lse_output.is_contiguous():
        raise ValueError("output and lse_output must be contiguous")
    if attn_sink is not None:
        if attn_sink.device != out0.device or attn_sink.dtype != torch.float32:
            raise ValueError("attn_sink must be float32 on the output device")
        if attn_sink.numel() < heads:
            raise ValueError(f"attn_sink must have at least {heads} entries, got {attn_sink.numel()}")

    n_elements = rows * heads * dim
    block = 4096
    sink_arg = attn_sink if attn_sink is not None else lse_output
    _merge_three_tier_log2_kernel[(triton.cdiv(n_elements, block),)](
        out0,
        out1,
        out2,
        lse0_log2,
        lse1_log2,
        lse2_log2,
        sink_arg,
        output,
        lse_output,
        n_elements,
        dim,
        heads,
        has_sink=attn_sink is not None,
        block=block,
        num_warps=4,
    )
    return output, lse_output


__all__ = [
    "merge_four_tier_outputs_log2",
    "merge_three_tier_outputs_log2",
    "merge_two_tier_outputs_fused_inplace",
]
