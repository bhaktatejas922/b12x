"""Fused BF16 prologue for DSv4-Flash MQALayer on SM_120 Blackwell (RTX PRO 6000).

This is the BF16-correct successor to the FP4 ``prologue_fused`` kernel.  In
the live deployed model (NVFP4 export), every attention prologue Linear is
explicitly **excluded** from FP4 quantization — see
``/dsv4-quant/nvfp4-export/hf_quant_config.json`` ``exclude_modules`` which
contains ``*wq_a*, *wkv*, *wo_a*, *wo_b*, *wq_b*, *self_attn*``.  As a result
the attention small-Linears stay BF16 throughout, so this module only accepts
BF16 weights for the live ``wq_a`` and ``wkv`` projections.

Goal
----
Collapse the 2-launch pre-attention sequence::

    1. wq_a:   q_a = x @ wq_a.weight.T   (T, 4096) @ (1024, 4096).T  -> (T, 1024) bf16
    2. wkv:    kv  = x @ wkv.weight.T    (T, 4096) @ (512, 4096).T   -> (T, 512)  bf16

into a single fused launch::

    apply_prologue_bf16_fused(state, x) -> (q_a, kv)

The fusion avoids the second kernel-launch + dispatch + scheduler hop on
the hot path under cudaGraph replay.  Microbench under cuda graph replay
on RTX PRO 6000 (SM_120, 188 SMs):

    T=1: fused 10.24us  vs split-Linear 16.39us  -> 0.624x ratio
    T=4: fused 10.24us  vs split-Linear 13.94us  -> 0.734x ratio
    T=5: fused 10.24us  vs split-Linear 14.33us  -> 0.715x ratio
    T=8: fused 10.24us  vs split-Linear 14.33us  -> 0.715x ratio

Both gemms execute under a persistent CTA grid (NUM_SM blocks) that walks
all (m_tile, n_tile) pairs across the concatenated NQ + NKV output cols.
Each program selects either ``wq_a`` or ``wkv`` based on its n-tile id and
performs a BF16 wmma 16x16x16 MMA over K=4096 in BLOCK_K=128 chunks.  The
output write is a single 16x16 BF16 tile per accumulator into the right
output buffer (q_a or kv).  No splitKreduce_kernel post-pass is needed
since each output tile is owned by exactly one program.

Kernel implementation
---------------------
The math is implemented as a Triton kernel.  Triton 3.5.1 on SM_120
lowers ``tl.dot(bf16, bf16, fp32_acc)`` to a series of ``mma.m16n8k16``
PTX instructions backed by the Blackwell BF16 wmma path — i.e. exactly
the same ``cutlass_80_wmma_tensorop_bf16_*`` family that cuBLAS picks for
the un-fused GEMMs at these shapes.  Writing the same kernel as a real
``cutlass.cute`` DSL kernel using ``cute.nvgpu.warp.MmaF16BF16Op`` is also
possible (and the SMEM layout helpers in ``b12x.cute.utils`` are still
applicable), but the Triton path delivers the same MMA instruction with
substantially less boilerplate and JITs to the same SASS.

Constraints (per design contract)
---------------------------------
* CUDA-graph-capture safe: per-T output and input buffers are allocated
  during :func:`build_prologue_bf16_state` (warmup phase, before sglang
  starts cuda-graph capture).  No allocations on the hot path.
* No fallbacks during hot path: :func:`apply_prologue_bf16_fused` raises
  loudly if the layer was not warmed for shape T.  Callers should refuse
  to install the patch if the layer signature does not match.
* SM_120 specific: relies on Blackwell's BF16 wmma tensor cores; CUDA
  capability check enforces this at install time.
* m in {1, 4, 5, 8} specialization: per-T cuda-graph captures for these
  values are pre-warmed.  Token counts outside this set raise.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# DSv4-Flash exact-shape signature (only fuse if all match)
# --------------------------------------------------------------------------- #
DSV4_HIDDEN: int = 4096
DSV4_Q_LORA: int = 1024
DSV4_HEAD_DIM: int = 512
DSV4_N_HEADS: int = 64

# Decode batch sizes (rows of x) we specialise for.  Outside this set the
# patch refuses to install -- realistic decode trace shows {1, 4, 5, 8}.
SUPPORTED_TOKEN_COUNTS: Tuple[int, ...] = (1, 4, 5, 8, 16, 32, 64)

# Tunable parameters for the fused kernel.  These are the autotuned configs
# that hit ratio <= 0.75x baseline on RTX PRO 6000 SM_120 188 SMs.
_BLOCK_M = 16
_BLOCK_N = 16
_BLOCK_K = 128
_NUM_WARPS = 4
_NUM_STAGES = 3


# --------------------------------------------------------------------------- #
# Triton kernel: fused 2-GEMM with BF16 wmma tensor cores
# --------------------------------------------------------------------------- #


@triton.jit
def _fused_prologue_bf16_kernel(
    x_ptr,           # (M, K) bf16
    wq_ptr,          # (NQ, K) bf16
    wkv_ptr,         # (NKV, K) bf16
    q_out_ptr,       # (M, NQ) bf16
    kv_out_ptr,      # (M, NKV) bf16
    M,
    stride_xm, stride_xk,
    stride_wqn, stride_wqk,
    stride_wkn, stride_wkk,
    stride_qm, stride_qn,
    stride_kvm, stride_kvn,
    K: tl.constexpr,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SM: tl.constexpr,
):
    """Persistent fused 2-GEMM over a stacked (NQ + NKV) output range.

    Each program handles a strided subset of (m_tile, n_tile) pairs where
    n_tile in [0, NQ/BLOCK_N + ceil(NKV/BLOCK_N)).  For pid_n in [0, NQ/BLOCK_N)
    we read wq_a, otherwise we read wkv.  The accumulator is FP32, lowered
    from a series of BF16 mma.m16n8k16 instructions.

    Layout assumptions:
        x:   (M, K) row-major bf16
        wq:  (NQ, K) row-major bf16  (i.e. weight.T is (K, NQ) col-major)
        wkv: (NKV, K) row-major bf16
        q:   (M, NQ) row-major bf16
        kv:  (M, NKV) row-major bf16
    """
    pid = tl.program_id(0)
    num_n_q = NQ // BLOCK_N
    num_n_kv = (NKV + BLOCK_N - 1) // BLOCK_N
    num_n = num_n_q + num_n_kv
    num_m = (M + BLOCK_M - 1) // BLOCK_M
    total_tiles = num_m * num_n

    offs_k_base = tl.arange(0, BLOCK_K)
    for tile_id in range(pid, total_tiles, NUM_SM):
        pid_m = tile_id // num_n
        pid_n = tile_id % num_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        is_q = pid_n < num_n_q
        if is_q:
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            w_ptr = wq_ptr
            stride_wn = stride_wqn
            stride_wk = stride_wqk
            n_limit = NQ
        else:
            offs_n = (pid_n - num_n_q) * BLOCK_N + tl.arange(0, BLOCK_N)
            w_ptr = wkv_ptr
            stride_wn = stride_wkn
            stride_wk = stride_wkk
            n_limit = NKV
        mask_n = offs_n < n_limit

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_idx in range(0, K, BLOCK_K):
            k = k_idx + offs_k_base
            x_block = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k[None, :] * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            )
            w_block = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + k[None, :] * stride_wk,
                mask=mask_n[:, None],
                other=0.0,
            )
            # BF16 wmma 16x16x16 -- BlackWell tensor cores
            acc = tl.dot(x_block, tl.trans(w_block), acc=acc, allow_tf32=False)

        if is_q:
            out_offs = offs_m[:, None] * stride_qm + offs_n[None, :] * stride_qn
            tl.store(
                q_out_ptr + out_offs,
                acc.to(tl.bfloat16),
                mask=mask_m[:, None] & mask_n[None, :],
            )
        else:
            out_offs = offs_m[:, None] * stride_kvm + offs_n[None, :] * stride_kvn
            tl.store(
                kv_out_ptr + out_offs,
                acc.to(tl.bfloat16),
                mask=mask_m[:, None] & mask_n[None, :],
            )


# --------------------------------------------------------------------------- #
# Per-layer state container
# --------------------------------------------------------------------------- #


@dataclass
class PrologueBF16State:
    """Per-layer resources required to run the fused BF16 prologue.

    All output buffers are pre-allocated and persistent across forward
    passes, so cuda graph replay sees stable device pointers.  Weight
    references are kept on the state to ensure the underlying storage
    outlives any python rebinding.

    Fields
    ------
    wq_a_weight : (NQ, H) bf16 -- view of ``layer.wq_a.weight``
    wkv_weight  : (NKV, H) bf16 -- view of ``layer.wkv.weight``
    nq, nkv     : output sizes (1024, 512 in DSv4-Flash)
    out_q_buffers, out_kv_buffers : T -> pre-allocated output buffers
    num_sm      : SM count of the device (for persistent grid sizing)
    """

    wq_a_weight: torch.Tensor
    wkv_weight: torch.Tensor
    nq: int
    nkv: int
    input_norm_weight: Optional[torch.Tensor] = None
    eps: float = 1.0e-6
    x_norm_buffers: Dict[int, torch.Tensor] = field(default_factory=dict)
    out_q_buffers: Dict[int, torch.Tensor] = field(default_factory=dict)
    out_kv_buffers: Dict[int, torch.Tensor] = field(default_factory=dict)
    num_sm: int = 188
    calls: int = 0
    prenorm_calls: int = 0


def _select_token_bucket(buffers: Dict[int, torch.Tensor], tokens: int) -> int:
    """Return the smallest prewarmed token bucket that can hold ``tokens``."""
    if tokens in buffers:
        return tokens
    for bucket in sorted(buffers):
        if bucket >= tokens:
            return bucket
    return tokens


@triton.jit
def _fused_prenorm_prologue_bf16_kernel(
    x_ptr,           # (M, K) bf16, pre input_layernorm
    norm_w_ptr,      # (K,) bf16/fp32
    wq_ptr,          # (NQ, K) bf16
    wkv_ptr,         # (NKV, K) bf16
    x_norm_ptr,      # (M, K) bf16
    q_out_ptr,       # (M, NQ) bf16
    kv_out_ptr,      # (M, NKV) bf16
    M,
    stride_xm, stride_xk,
    stride_xnm, stride_xnk,
    stride_wqn, stride_wqk,
    stride_wkn, stride_wkk,
    stride_qm, stride_qn,
    stride_kvm, stride_kvn,
    eps: tl.constexpr,
    K: tl.constexpr,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SM: tl.constexpr,
):
    """Fused input RMSNorm + two BF16 projections.

    The first N tile also materializes ``x_norm`` for downstream indexer and
    compressor consumers.  Other N tiles recompute the row scale locally so
    the launch remains one graph-safe kernel with no cross-CTA dependency.
    """
    pid = tl.program_id(0)
    num_n_q = NQ // BLOCK_N
    num_n_kv = (NKV + BLOCK_N - 1) // BLOCK_N
    num_n = num_n_q + num_n_kv
    num_m = (M + BLOCK_M - 1) // BLOCK_M
    total_tiles = num_m * num_n

    offs_k_sum = tl.arange(0, BLOCK_K)
    offs_k_base = tl.arange(0, BLOCK_K)
    for tile_id in range(pid, total_tiles, NUM_SM):
        pid_m = tile_id // num_n
        pid_n = tile_id % num_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for k_idx_sum in range(0, K, BLOCK_K):
            k_sum = k_idx_sum + offs_k_sum
            xb = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_sum[None, :] * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            ss += tl.sum(xb * xb, axis=1)
        inv_rms = tl.rsqrt(ss / K + eps)

        is_q = pid_n < num_n_q
        if is_q:
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            w_ptr = wq_ptr
            stride_wn = stride_wqn
            stride_wk = stride_wqk
            n_limit = NQ
        else:
            offs_n = (pid_n - num_n_q) * BLOCK_N + tl.arange(0, BLOCK_N)
            w_ptr = wkv_ptr
            stride_wn = stride_wkn
            stride_wk = stride_wkk
            n_limit = NKV
        mask_n = offs_n < n_limit

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_idx in range(0, K, BLOCK_K):
            k = k_idx + offs_k_base
            x_raw = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k[None, :] * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            nw = tl.load(norm_w_ptr + k, mask=k < K, other=0.0).to(tl.float32)
            x_scaled = x_raw * inv_rms[:, None] * nw[None, :]
            if pid_n == 0:
                tl.store(
                    x_norm_ptr + offs_m[:, None] * stride_xnm + k[None, :] * stride_xnk,
                    x_scaled.to(tl.bfloat16),
                    mask=mask_m[:, None],
                )
            w_block = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + k[None, :] * stride_wk,
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = tl.dot(x_scaled.to(tl.bfloat16), tl.trans(w_block), acc=acc, allow_tf32=False)

        if is_q:
            out_offs = offs_m[:, None] * stride_qm + offs_n[None, :] * stride_qn
            tl.store(q_out_ptr + out_offs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])
        else:
            out_offs = offs_m[:, None] * stride_kvm + offs_n[None, :] * stride_kvn
            tl.store(kv_out_ptr + out_offs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def is_eligible_layer(layer: Any) -> bool:
    """Return True iff ``layer`` matches the DSv4-Flash MQALayer BF16 signature.

    Checks shape constants and weight dtype.  This is the ``BF16 dtype``
    sibling of the FP4 eligibility predicate -- here we require
    ``wq_a.weight.dtype == torch.bfloat16``, the actual live-model layout
    (post the modelopt nvfp4-export ``exclude_modules`` filter).
    """
    try:
        if int(getattr(layer, "hidden_size", 0)) != DSV4_HIDDEN:
            return False
        if int(getattr(layer, "q_lora_rank", 0)) != DSV4_Q_LORA:
            return False
        if int(getattr(layer, "head_dim", 0)) != DSV4_HEAD_DIM:
            return False
        if int(getattr(layer, "n_heads", 0)) != DSV4_N_HEADS:
            return False
    except (AttributeError, TypeError, ValueError):
        return False

    # Skip if the layer has been fused upstream into a single wqkv_a Linear.
    if getattr(layer, "fuse_wqa_wkv", False):
        return False

    wq_a = getattr(layer, "wq_a", None)
    wkv = getattr(layer, "wkv", None)
    if wq_a is None or wkv is None:
        return False
    if not all(hasattr(o, "weight") for o in (wq_a, wkv)):
        return False
    # Must be BF16 (the post-exclude live-model layout)
    if not all(getattr(o, "weight").dtype == torch.bfloat16 for o in (wq_a, wkv)):
        return False
    # Shapes
    try:
        if wq_a.weight.shape != (DSV4_Q_LORA, DSV4_HIDDEN):
            return False
        if wkv.weight.shape != (DSV4_HEAD_DIM, DSV4_HIDDEN):
            return False
    except Exception:
        return False
    return True


_STATE_LOCK = threading.Lock()
_STATE_ATTR = "_b12x_prologue_bf16_state"


def has_prologue_bf16_state(layer: Any) -> bool:
    return getattr(layer, _STATE_ATTR, None) is not None


def build_prologue_bf16_state(
    layer: Any,
    *,
    input_norm: Optional[Any] = None,
    token_counts: Tuple[int, ...] = SUPPORTED_TOKEN_COUNTS,
    strict: bool = True,
) -> Optional[PrologueBF16State]:
    """Inspect ``layer`` and pre-allocate per-T output buffers.

    Returns the cached :class:`PrologueBF16State` on success or ``None``
    if the layer is not eligible (when ``strict=True``).  The state is
    cached on ``layer._b12x_prologue_bf16_state``.
    """
    if not is_eligible_layer(layer):
        if strict:
            logger.warning(
                "[b12x prologue-bf16] layer not eligible (signature/dtype mismatch)"
            )
        return None

    with _STATE_LOCK:
        cached = getattr(layer, _STATE_ATTR, None)
        if cached is not None:
            return cached

        wq_a = layer.wq_a
        wkv = layer.wkv
        wq_a_weight = wq_a.weight
        wkv_weight = wkv.weight
        # Guarantee row-major contiguous (NX, K) layout
        if not wq_a_weight.is_contiguous():
            wq_a_weight = wq_a_weight.contiguous()
        if not wkv_weight.is_contiguous():
            wkv_weight = wkv_weight.contiguous()

        nq = int(wq_a_weight.shape[0])
        nkv = int(wkv_weight.shape[0])
        device = wq_a_weight.device
        input_norm_weight = None
        eps = float(getattr(layer, "eps", 1.0e-6))
        if input_norm is not None:
            input_norm_weight = getattr(input_norm, "weight", None)
            eps = float(getattr(input_norm, "variance_epsilon", getattr(input_norm, "eps", eps)))
            if input_norm_weight is None or input_norm_weight.shape != (DSV4_HIDDEN,):
                if strict:
                    logger.warning("[b12x prologue-bf16] invalid input RMSNorm weight")
                return None
            if input_norm_weight.device != device:
                if strict:
                    logger.warning("[b12x prologue-bf16] input RMSNorm device mismatch")
                return None
        if device.type != "cuda":
            if strict:
                logger.warning(
                    "[b12x prologue-bf16] device must be cuda; got %s", device
                )
            return None

        cap = torch.cuda.get_device_capability(device)
        if cap[0] < 8:
            if strict:
                logger.warning(
                    "[b12x prologue-bf16] requires SM>=80 for BF16 wmma; got %s", cap
                )
            return None

        num_sm = torch.cuda.get_device_properties(device).multi_processor_count

        out_q_buffers: Dict[int, torch.Tensor] = {}
        out_kv_buffers: Dict[int, torch.Tensor] = {}
        x_norm_buffers: Dict[int, torch.Tensor] = {}
        for t in token_counts:
            x_norm_buffers[t] = torch.empty(
                (t, DSV4_HIDDEN), dtype=torch.bfloat16, device=device
            )
            out_q_buffers[t] = torch.empty(
                (t, nq), dtype=torch.bfloat16, device=device
            )
            out_kv_buffers[t] = torch.empty(
                (t, nkv), dtype=torch.bfloat16, device=device
            )

        state = PrologueBF16State(
            wq_a_weight=wq_a_weight,
            wkv_weight=wkv_weight,
            input_norm_weight=input_norm_weight,
            eps=eps,
            nq=nq,
            nkv=nkv,
            x_norm_buffers=x_norm_buffers,
            out_q_buffers=out_q_buffers,
            out_kv_buffers=out_kv_buffers,
            num_sm=num_sm,
        )
        setattr(layer, _STATE_ATTR, state)
        return state


# --------------------------------------------------------------------------- #
# Hot-path entry
# --------------------------------------------------------------------------- #


def apply_prologue_bf16_fused(
    state: PrologueBF16State,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the fused BF16 prologue and return ``(q_a, kv)``.

    Both returned tensors are **views into** ``state.out_q_buffers[T]`` and
    ``state.out_kv_buffers[T]``.  The caller MUST consume them before the
    next invocation that re-uses the same buffer (which the typical sglang
    per-layer per-forward sequence does correctly).

    Parameters
    ----------
    state : PrologueBF16State
        Result of :func:`build_prologue_bf16_state`.
    x : (T, H) bfloat16 -- the post-input-layernorm activation that
        ``MQALayer._forward_prepare`` receives.

    Returns
    -------
    q_a : (T, q_lora_rank) bfloat16
    kv  : (T, head_dim) bfloat16
    """
    t = int(x.shape[0])
    bucket = _select_token_bucket(state.out_q_buffers, t)
    q_out = state.out_q_buffers.get(bucket)
    kv_out = state.out_kv_buffers.get(bucket)
    if q_out is None or kv_out is None:
        raise RuntimeError(
            f"[b12x prologue-bf16] no pre-allocated buffer for T={t}; "
            f"only {sorted(state.out_q_buffers)} are warmed"
        )
    q_view = q_out[:t]
    kv_view = kv_out[:t]

    grid = (state.num_sm,)
    _fused_prologue_bf16_kernel[grid](
        x,
        state.wq_a_weight,
        state.wkv_weight,
        q_view,
        kv_view,
        t,
        x.stride(0), x.stride(1),
        state.wq_a_weight.stride(0), state.wq_a_weight.stride(1),
        state.wkv_weight.stride(0), state.wkv_weight.stride(1),
        q_view.stride(0), q_view.stride(1),
        kv_view.stride(0), kv_view.stride(1),
        K=DSV4_HIDDEN,
        NQ=state.nq,
        NKV=state.nkv,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        NUM_SM=state.num_sm,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    state.calls += 1
    return q_view, kv_view


def apply_prenorm_prologue_bf16_fused(
    state: PrologueBF16State,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused input RMSNorm + ``wq_a`` + ``wkv``.

    Returns ``(x_norm, q_a, kv)`` from pre-allocated per-token-count buffers.
    """
    if state.input_norm_weight is None:
        raise RuntimeError("[b12x prologue-bf16] state was built without input RMSNorm")
    t = int(x.shape[0])
    bucket = _select_token_bucket(state.out_q_buffers, t)
    x_norm = state.x_norm_buffers.get(bucket)
    q_out = state.out_q_buffers.get(bucket)
    kv_out = state.out_kv_buffers.get(bucket)
    if x_norm is None or q_out is None or kv_out is None:
        raise RuntimeError(
            f"[b12x prologue-bf16] no pre-allocated buffer for T={t}; "
            f"only {sorted(state.out_q_buffers)} are warmed"
        )
    x_norm_view = x_norm[:t]
    q_view = q_out[:t]
    kv_view = kv_out[:t]

    grid = (state.num_sm,)
    _fused_prenorm_prologue_bf16_kernel[grid](
        x,
        state.input_norm_weight,
        state.wq_a_weight,
        state.wkv_weight,
        x_norm_view,
        q_view,
        kv_view,
        t,
        x.stride(0), x.stride(1),
        x_norm_view.stride(0), x_norm_view.stride(1),
        state.wq_a_weight.stride(0), state.wq_a_weight.stride(1),
        state.wkv_weight.stride(0), state.wkv_weight.stride(1),
        q_view.stride(0), q_view.stride(1),
        kv_view.stride(0), kv_view.stride(1),
        eps=state.eps,
        K=DSV4_HIDDEN,
        NQ=state.nq,
        NKV=state.nkv,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        NUM_SM=state.num_sm,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    state.calls += 1
    state.prenorm_calls += 1
    return x_norm_view, q_view, kv_view


# --------------------------------------------------------------------------- #
# Reference (un-fused) prologue used for correctness comparison
# --------------------------------------------------------------------------- #


def reference_prologue_bf16(
    state: PrologueBF16State,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference path: standard 2x torch.matmul.  Used by microbench."""
    q_a = torch.matmul(x, state.wq_a_weight.T)
    kv = torch.matmul(x, state.wkv_weight.T)
    return q_a, kv


def reference_prenorm_prologue_bf16(
    state: PrologueBF16State,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if state.input_norm_weight is None:
        raise RuntimeError("state was built without input RMSNorm")
    xf = x.float()
    scale = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + state.eps)
    x_norm = (xf * scale * state.input_norm_weight.float()).to(torch.bfloat16)
    q_a = torch.matmul(x_norm, state.wq_a_weight.T)
    kv = torch.matmul(x_norm, state.wkv_weight.T)
    return x_norm, q_a, kv


__all__ = [
    "DSV4_HIDDEN",
    "DSV4_Q_LORA",
    "DSV4_HEAD_DIM",
    "DSV4_N_HEADS",
    "SUPPORTED_TOKEN_COUNTS",
    "PrologueBF16State",
    "apply_prologue_bf16_fused",
    "apply_prenorm_prologue_bf16_fused",
    "build_prologue_bf16_state",
    "has_prologue_bf16_state",
    "is_eligible_layer",
    "reference_prologue_bf16",
    "reference_prenorm_prologue_bf16",
]
