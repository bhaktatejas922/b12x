"""DSv4 sparse MLA prefill prototype for adjacent-row index reuse.

This kernel is deliberately narrower than ``kernel_dsv4``.  It targets the
observed live prefill contract:

* q_all: bf16[rows, 64, 512]
* kv_cache: FP8/uint8 page-major DSv4 cache, packed width 584
* page_table_1: int32[rows, 128]
* active_token_counts: int32[rows], expected to be 128

The CTA covers two adjacent query rows and one 16-head tile.  It uses two
warps: each warp owns one query row, while warp 0 stages K/V from the first row
in the pair into shared memory once per 32-token tile.  This is exact when the
two adjacent rows have identical sparse indices and active lengths.  The live
prefill measurements show high adjacent locality but not guaranteed equality,
so this module stays opt-in and benchmark-facing until the fallback/union path
is implemented.
"""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import os
import warnings

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Uint32

from b12x.cute.fp4 import get_ptr_as_int64, shared_ptr_to_u32
from b12x.cute.utils import current_cuda_stream
from b12x.runtime_control import raise_if_kernel_resolution_frozen

from .kernel_dsv4 import (
    _DSV4_DEFAULT_SM_SCALE,
    _DSV4_DEFAULT_SM_SCALE_LOG2,
    _EAGER_HOST_LAUNCHER_CACHE_SIZE,
    _MLA_HEADS_PER_TILE,
    _MLA_NOPE_DIM,
    _MLA_NOPE_GROUP_Q_U32,
    _MLA_NOPE_GROUP_Q_VECS,
    _MLA_NOPE_QK_NUM_MMA_D,
    _MLA_KV_NOPE_QK_GROUP_BYTES,
    _MLA_KV_NOPE_QK_STRIDE_128B,
    _MLA_KV_NOPE_QK_STAGE_BYTES,
    _MLA_KV_STAGE_BYTES,
    _MLA_Q_NOPE_STAGE_BYTES,
    _MLA_NOPE_GROUP_KV_U32,
    _MLA_NOPE_GROUP_KV_VECS,
    _MLA_NOPE_U32_OFFSET,
    _MLA_NUM_MMA_KV,
    _MLA_Q_STAGE_BYTES,
    _MLA_QK_NUM_MMA_D,
    _MLA_ROPE_U32_OFFSET,
    _MLA_ROPE_VECS,
    _MLA_SCALE_GROUPS,
    _MLA_SCALE_STAGE_ELEMS,
    _MLA_TOKEN_TILE,
    _MLA_VO_NUM_MMA_D,
    _MLA_WARP_THREADS,
    _accumulate_pv_groups_from_p_frag_staged,
    _accumulate_scaled_score_frag,
    _clamp_active_token_count,
    _cp_async_load_128b_pred,
    _extract_packed_kv_runtime_views,
    _fill_normalized_p_frag_from_scores,
    _literal_qk_mma_into_sfrag_bf16,
    _literal_qk_mma_into_sfrag_mxfp8_raw,
    _literal_pv_mma_into_ofrag_bf16,
    _log2_approx_ftz_f32,
    _page_major_num_tokens,
    _permuted_offset_128b,
    _pipeline_stage_q_async,
    _qk_compute_from_staged_data,
    _smem_addr_from_b128_offset,
    _stage_all_token_scales,
    _stage_kv_u32_block_async,
    _stage_token_indices,
    _store_output_groups,
    _store_partial_lse,
    _tensor_meta_key,
    _torch_to_cutlass_dtype,
    _to_kernel_tensor,
    _update_softmax_stats_b2,
    _view_last_dim_as_u32,
    _zero_output_frag,
    _zero_score_frag,
)
from .reference_dsv4 import _MLA_GROUP_SIZE, _MLA_HEAD_DIM, _MLA_PACKED_DIM
from .traits_dsv4 import select_sparse_mla_traits


_PREFILL_Q_TILE = 2
_PREFILL_HEADS = 64
_PREFILL_TOPK = 128
_PREFILL_UNION_TOPK = _PREFILL_TOPK * 2
_PREFILL_ACTIVE_ALL = -1
_PREFILL_Q_STAGE_BYTES = _PREFILL_Q_TILE * _MLA_Q_STAGE_BYTES
_PREFILL_SHARED_BYTES = (
    _PREFILL_Q_STAGE_BYTES
    + _MLA_KV_STAGE_BYTES
    + _MLA_TOKEN_TILE * 4
    + _MLA_SCALE_STAGE_ELEMS * 4
)
_PREFILL_MULTI_Q_ROWS = 16
_PREFILL_MULTI_Q_HEADS = 4
_PREFILL_MULTI_Q4_ROWS = 4
_PREFILL_MULTI_Q4_HEADS = 16
_PREFILL_MULTI_Q4_HEADS_PER_WARP = 4
_PREFILL_MULTI_Q_Q_STAGE_BYTES = _PREFILL_MULTI_Q_HEADS * _MLA_Q_STAGE_BYTES
_PREFILL_MULTI_Q_STREAM_Q_STAGE_BYTES = _PREFILL_MULTI_Q_HEADS * _MLA_Q_NOPE_STAGE_BYTES
_PREFILL_MULTI_Q_TOKEN_MASK_BYTES = _MLA_TOKEN_TILE * 4
_PREFILL_MULTI_Q_SHARED_BYTES = (
    _PREFILL_MULTI_Q_Q_STAGE_BYTES
    + _MLA_KV_STAGE_BYTES
    + _MLA_TOKEN_TILE * 4
    + _PREFILL_MULTI_Q_TOKEN_MASK_BYTES
    + _MLA_SCALE_STAGE_ELEMS * 4
)
_PREFILL_MULTI_Q_STREAM_SHARED_BYTES = (
    _PREFILL_MULTI_Q_STREAM_Q_STAGE_BYTES
    + _MLA_KV_STAGE_BYTES
    + _MLA_TOKEN_TILE * 4
    + _PREFILL_MULTI_Q_TOKEN_MASK_BYTES
    + _MLA_SCALE_STAGE_ELEMS * 4
)


def _launcher_cache_lookup(
    kernel: object,
    cache_key: tuple[object, ...],
):
    cache = getattr(kernel, "_eager_host_launchers", None)
    if cache is None:
        cache = OrderedDict()
        setattr(kernel, "_eager_host_launchers", cache)
        return cache, None
    compiled = cache.get(cache_key)
    if compiled is not None:
        cache.move_to_end(cache_key)
    return cache, compiled


def _run_cached_host_launcher(
    kernel: object,
    cache_key: tuple[object, ...],
    args: tuple[object, ...],
) -> None:
    cache, compiled = _launcher_cache_lookup(kernel, cache_key)
    if compiled is None:
        raise_if_kernel_resolution_frozen(
            "DSv4 prefill eager host launcher compile",
            target=kernel,
            cache_key=cache_key,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Cache is disabled as user wants to compile only.",
                category=UserWarning,
            )
            compiled = kernel(*args, compile_only=True)
        cache[cache_key] = compiled
        if len(cache) > _EAGER_HOST_LAUNCHER_CACHE_SIZE:
            cache.popitem(last=False)
    exe_args, _ = compiled.generate_execution_args(*args)
    compiled.run_compiled_program(exe_args)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def get_sparse_mla_prefill_shared_storage_cls():
    class SharedStorage:
        pass

    SharedStorage.__annotations__ = {
        "q_stage": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, int(_PREFILL_Q_STAGE_BYTES)],
            128,
        ],
        "kv_stage_a": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, int(_MLA_KV_STAGE_BYTES)],
            128,
        ],
        "token_idx": cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, _MLA_TOKEN_TILE],
            16,
        ],
        "token_mask": cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, _MLA_TOKEN_TILE],
            16,
        ],
        "token_scale_a": cute.struct.Align[
            cute.struct.MemRange[cutlass.Float32, _MLA_SCALE_STAGE_ELEMS],
            16,
        ],
    }
    return cute.struct(SharedStorage)


def get_sparse_mla_prefill_multiq_shared_storage_cls():
    class SharedStorage:
        pass

    SharedStorage.__annotations__ = {
        "q_stage": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, int(_PREFILL_MULTI_Q_Q_STAGE_BYTES)],
            128,
        ],
        "kv_stage_a": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, int(_MLA_KV_STAGE_BYTES)],
            128,
        ],
        "token_idx": cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, _MLA_TOKEN_TILE],
            16,
        ],
        "token_mask": cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, _MLA_TOKEN_TILE],
            16,
        ],
        "token_scale_a": cute.struct.Align[
            cute.struct.MemRange[cutlass.Float32, _MLA_SCALE_STAGE_ELEMS],
            16,
        ],
    }
    return cute.struct(SharedStorage)


def get_sparse_mla_prefill_multiq_stream_shared_storage_cls():
    class SharedStorage:
        pass

    SharedStorage.__annotations__ = {
        "q_stage": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, int(_PREFILL_MULTI_Q_STREAM_Q_STAGE_BYTES)],
            128,
        ],
        "kv_stage_a": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, int(_MLA_KV_STAGE_BYTES)],
            128,
        ],
        "token_idx": cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, _MLA_TOKEN_TILE],
            16,
        ],
        "token_mask": cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, _MLA_TOKEN_TILE],
            16,
        ],
        "token_scale_a": cute.struct.Align[
            cute.struct.MemRange[cutlass.Float32, _MLA_SCALE_STAGE_ELEMS],
            16,
        ],
    }
    return cute.struct(SharedStorage)


@cute.jit
def _prefill_stage_pair_union_tokens(
    token_table: cute.Tensor,
    token_masks: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sTokenMask: cute.Tensor,
    pair_idx: Int32,
    token_base: Int32,
    token_end: Int32,
    lane: Int32,
):
    token_local = lane
    while token_local < Int32(_MLA_TOKEN_TILE):
        token_pos = token_base + token_local
        valid = token_pos < token_end
        sTokenIdx[token_local] = (
            Int32(token_table[pair_idx, token_pos]) if valid else Int32(-1)
        )
        sTokenMask[token_local] = (
            Int32(token_masks[pair_idx, token_pos]) if valid else Int32(0)
        )
        token_local += Int32(_MLA_WARP_THREADS)


@cute.jit
def _prefill_stage_pair_token_indices(
    token_table: cute.Tensor,
    sTokenIdx: cute.Tensor,
    pair_idx: Int32,
    token_base: Int32,
    token_end: Int32,
    lane: Int32,
):
    token_local = lane
    while token_local < Int32(_MLA_TOKEN_TILE):
        token_pos = token_base + token_local
        sTokenIdx[token_local] = (
            Int32(token_table[pair_idx, token_pos]) if token_pos < token_end else Int32(-1)
        )
        token_local += Int32(_MLA_WARP_THREADS)


@cute.jit
def _prefill_stage_q_rows_one_head_async(
    q_u32: cute.Tensor,
    row_base: Int32,
    head_idx: Int32,
    base_u32: Int32,
    vecs_per_row: Int32,
    row_stride_128b: Int32,
    q_base_addr: Int32,
    lane: Int32,
):
    """Stage 16 query rows for one head into the standard m16 Q layout."""

    linear = lane
    total = Int32(_PREFILL_MULTI_Q_ROWS) * vecs_per_row
    num_rows = Int32(q_u32.shape[0])
    num_heads = Int32(q_u32.shape[1])
    row_stride_u32 = Int32(q_u32.shape[2])
    q_row_stride_u32 = num_heads * row_stride_u32
    while linear < total:
        row_local = linear // vecs_per_row
        vec_idx = linear - row_local * vecs_per_row
        q_idx = row_base + row_local
        dst_addr = _smem_addr_from_b128_offset(
            q_base_addr,
            _permuted_offset_128b(row_local, vec_idx, row_stride_128b),
        )
        valid = Int32(0)
        safe_q_idx = Int32(0)
        safe_head_idx = Int32(0)
        if q_idx < num_rows and head_idx < num_heads:
            valid = Int32(1)
            safe_q_idx = q_idx
            safe_head_idx = head_idx
        src_u32 = base_u32 + vec_idx * Int32(4)
        _cp_async_load_128b_pred(
            dst_addr,
            get_ptr_as_int64(
                q_u32,
                safe_q_idx * q_row_stride_u32 + safe_head_idx * row_stride_u32 + src_u32,
            ),
            valid,
        )
        linear += Int32(_MLA_WARP_THREADS)


@cute.jit
def _prefill_pipeline_stage_q_rows_one_head_async(
    q_u32: cute.Tensor,
    q_base_addr: Int32,
    row_base: Int32,
    head_idx: Int32,
    lane: Int32,
):
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _prefill_stage_q_rows_one_head_async(
            q_u32,
            row_base,
            head_idx,
            group_idx * Int32(_MLA_NOPE_GROUP_Q_U32),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            q_base_addr + group_idx * Int32(_MLA_Q_NOPE_STAGE_BYTES),
            lane,
        )
    _prefill_stage_q_rows_one_head_async(
        q_u32,
        row_base,
        head_idx,
        Int32(_MLA_NOPE_DIM // 2),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
        q_base_addr + Int32(_MLA_SCALE_GROUPS * _MLA_Q_NOPE_STAGE_BYTES),
        lane,
    )
    cute.arch.cp_async_commit_group()


@cute.jit
def _prefill_stage_q_rows4_heads4_async(
    q_u32: cute.Tensor,
    row_base: Int32,
    head_base: Int32,
    base_u32: Int32,
    vecs_per_row: Int32,
    row_stride_128b: Int32,
    q_base_addr: Int32,
    lane: Int32,
):
    """Stage a 4-query-row x 4-head tile into one standard m16 Q layout."""

    linear = lane
    total = Int32(16) * vecs_per_row
    num_rows = Int32(q_u32.shape[0])
    num_heads = Int32(q_u32.shape[1])
    row_stride_u32 = Int32(q_u32.shape[2])
    q_row_stride_u32 = num_heads * row_stride_u32
    while linear < total:
        m_local = linear // vecs_per_row
        vec_idx = linear - m_local * vecs_per_row
        row_local = m_local // Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
        head_local = m_local - row_local * Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
        q_idx = row_base + row_local
        head_idx = head_base + head_local
        dst_addr = _smem_addr_from_b128_offset(
            q_base_addr,
            _permuted_offset_128b(m_local, vec_idx, row_stride_128b),
        )
        valid = Int32(0)
        safe_q_idx = Int32(0)
        safe_head_idx = Int32(0)
        if q_idx < num_rows and head_idx < num_heads:
            valid = Int32(1)
            safe_q_idx = q_idx
            safe_head_idx = head_idx
        src_u32 = base_u32 + vec_idx * Int32(4)
        _cp_async_load_128b_pred(
            dst_addr,
            get_ptr_as_int64(
                q_u32,
                safe_q_idx * q_row_stride_u32 + safe_head_idx * row_stride_u32 + src_u32,
            ),
            valid,
        )
        linear += Int32(_MLA_WARP_THREADS)


@cute.jit
def _prefill_pipeline_stage_q_rows4_heads4_async(
    q_u32: cute.Tensor,
    q_base_addr: Int32,
    row_base: Int32,
    head_base: Int32,
    lane: Int32,
):
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _prefill_stage_q_rows4_heads4_async(
            q_u32,
            row_base,
            head_base,
            group_idx * Int32(_MLA_NOPE_GROUP_Q_U32),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            q_base_addr + group_idx * Int32(_MLA_Q_NOPE_STAGE_BYTES),
            lane,
        )
    _prefill_stage_q_rows4_heads4_async(
        q_u32,
        row_base,
        head_base,
        Int32(_MLA_NOPE_DIM // 2),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
        q_base_addr + Int32(_MLA_SCALE_GROUPS * _MLA_Q_NOPE_STAGE_BYTES),
        lane,
    )
    cute.arch.cp_async_commit_group()


@cute.jit
def _prefill_mask_score_frag_for_active_q_slot(
    score_frag: cute.Tensor,
    active_q_slot: Int32,
    warp_q_slot: Int32,
):
    if active_q_slot != Int32(_PREFILL_ACTIVE_ALL) and warp_q_slot != active_q_slot:
        for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
            for reg_id in cutlass.range_constexpr(8):
                score_frag[0, mma_kv, reg_id] = Float32(-Float32.inf)


@cute.jit
def _prefill_qk_compute_rows16_one_head_from_staged_data(
    score_frag: cute.Tensor,
    q_base_addr: Int32,
    kv_nope_base_addr: Int32,
    kv_rope_base_addr: Int32,
    sScale: cute.Tensor,
    sTokenIdx: cute.Tensor,
    row_base: Int32,
    head_idx: Int32,
    tile_tokens: Int32,
    sm_scale_log2: Float32,
    num_rows: Int32,
    num_heads: Int32,
    num_kv: Int32,
    lane: Int32,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    _zero_score_frag(score_frag)
    frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        frag_tmp = cute.make_rmem_tensor(frag_layout, Float32)
        _zero_score_frag(frag_tmp)
        _literal_qk_mma_into_sfrag_mxfp8_raw(
            frag_tmp,
            q_base_addr + group_idx * Int32(_MLA_Q_NOPE_STAGE_BYTES),
            kv_nope_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
            lane,
            Int32(0),
            Int32(1),
            Int32(_MLA_NUM_MMA_KV),
            Int32(_MLA_NOPE_QK_NUM_MMA_D),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
        )
        _accumulate_scaled_score_frag(
            score_frag,
            frag_tmp,
            sScale,
            group_idx * Int32(_MLA_TOKEN_TILE),
            lane,
        )

    frag_rope = cute.make_rmem_tensor(frag_layout, Float32)
    _zero_score_frag(frag_rope)
    _literal_qk_mma_into_sfrag_bf16(
        frag_rope,
        q_base_addr + Int32(_MLA_SCALE_GROUPS * _MLA_Q_NOPE_STAGE_BYTES),
        kv_rope_base_addr,
        lane,
        Int32(0),
        Int32(1),
        Int32(_MLA_NUM_MMA_KV),
        Int32(_MLA_QK_NUM_MMA_D),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
    )
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            score_frag[0, mma_kv, reg_id] = Float32(score_frag[0, mma_kv, reg_id] + frag_rope[0, mma_kv, reg_id])

    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            row_slot = (reg_id % 4) // 2
            row_local = lane_group + Int32(8) * row_slot
            q_idx = row_base + row_local
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            token_idx = Int32(sTokenIdx[token_local])
            valid = token_local < tile_tokens
            if valid:
                valid = valid and token_idx >= Int32(0)
            if valid:
                valid = valid and token_idx < num_kv
            if valid:
                valid = valid and q_idx < num_rows
            if valid:
                valid = valid and head_idx < num_heads
            score_frag[0, mma_kv, reg_id] = (
                Float32(score_frag[0, mma_kv, reg_id] * sm_scale_log2)
                if valid
                else Float32(-Float32.inf)
            )
    cute.arch.sync_threads()


@cute.jit
def _prefill_qk_compute_rows16_one_head_stream_q_from_staged_kv(
    score_frag: cute.Tensor,
    q_u32: cute.Tensor,
    q_base_addr: Int32,
    kv_nope_base_addr: Int32,
    kv_rope_base_addr: Int32,
    sScale: cute.Tensor,
    sTokenIdx: cute.Tensor,
    row_base: Int32,
    head_idx: Int32,
    tile_tokens: Int32,
    sm_scale_log2: Float32,
    num_rows: Int32,
    num_heads: Int32,
    num_kv: Int32,
    lane: Int32,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    _zero_score_frag(score_frag)
    frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _prefill_stage_q_rows_one_head_async(
            q_u32,
            row_base,
            head_idx,
            group_idx * Int32(_MLA_NOPE_GROUP_Q_U32),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            q_base_addr,
            lane,
        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        frag_tmp = cute.make_rmem_tensor(frag_layout, Float32)
        _zero_score_frag(frag_tmp)
        _literal_qk_mma_into_sfrag_mxfp8_raw(
            frag_tmp,
            q_base_addr,
            kv_nope_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
            lane,
            Int32(0),
            Int32(1),
            Int32(_MLA_NUM_MMA_KV),
            Int32(_MLA_NOPE_QK_NUM_MMA_D),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
        )
        _accumulate_scaled_score_frag(
            score_frag,
            frag_tmp,
            sScale,
            group_idx * Int32(_MLA_TOKEN_TILE),
            lane,
        )
        cute.arch.sync_threads()

    _prefill_stage_q_rows_one_head_async(
        q_u32,
        row_base,
        head_idx,
        Int32(_MLA_NOPE_DIM // 2),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
        q_base_addr,
        lane,
    )
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()
    frag_rope = cute.make_rmem_tensor(frag_layout, Float32)
    _zero_score_frag(frag_rope)
    _literal_qk_mma_into_sfrag_bf16(
        frag_rope,
        q_base_addr,
        kv_rope_base_addr,
        lane,
        Int32(0),
        Int32(1),
        Int32(_MLA_NUM_MMA_KV),
        Int32(_MLA_QK_NUM_MMA_D),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
    )
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            score_frag[0, mma_kv, reg_id] = Float32(score_frag[0, mma_kv, reg_id] + frag_rope[0, mma_kv, reg_id])
    cute.arch.sync_threads()

    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            row_slot = (reg_id % 4) // 2
            row_local = lane_group + Int32(8) * row_slot
            q_idx = row_base + row_local
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            token_idx = Int32(sTokenIdx[token_local])
            valid = token_local < tile_tokens
            if valid:
                valid = valid and token_idx >= Int32(0)
            if valid:
                valid = valid and token_idx < num_kv
            if valid:
                valid = valid and q_idx < num_rows
            if valid:
                valid = valid and head_idx < num_heads
            score_frag[0, mma_kv, reg_id] = (
                Float32(score_frag[0, mma_kv, reg_id] * sm_scale_log2)
                if valid
                else Float32(-Float32.inf)
            )
    cute.arch.sync_threads()


@cute.jit
def _prefill_qk_compute_rows4_heads4_from_staged_data(
    score_frag: cute.Tensor,
    q_base_addr: Int32,
    kv_nope_base_addr: Int32,
    kv_rope_base_addr: Int32,
    sScale: cute.Tensor,
    sTokenIdx: cute.Tensor,
    row_base: Int32,
    head_base: Int32,
    tile_tokens: Int32,
    sm_scale_log2: Float32,
    num_rows: Int32,
    num_heads: Int32,
    num_kv: Int32,
    lane: Int32,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    _zero_score_frag(score_frag)
    frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        frag_tmp = cute.make_rmem_tensor(frag_layout, Float32)
        _zero_score_frag(frag_tmp)
        _literal_qk_mma_into_sfrag_mxfp8_raw(
            frag_tmp,
            q_base_addr + group_idx * Int32(_MLA_Q_NOPE_STAGE_BYTES),
            kv_nope_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
            lane,
            Int32(0),
            Int32(1),
            Int32(_MLA_NUM_MMA_KV),
            Int32(_MLA_NOPE_QK_NUM_MMA_D),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
        )
        _accumulate_scaled_score_frag(
            score_frag,
            frag_tmp,
            sScale,
            group_idx * Int32(_MLA_TOKEN_TILE),
            lane,
        )

    frag_rope = cute.make_rmem_tensor(frag_layout, Float32)
    _zero_score_frag(frag_rope)
    _literal_qk_mma_into_sfrag_bf16(
        frag_rope,
        q_base_addr + Int32(_MLA_SCALE_GROUPS * _MLA_Q_NOPE_STAGE_BYTES),
        kv_rope_base_addr,
        lane,
        Int32(0),
        Int32(1),
        Int32(_MLA_NUM_MMA_KV),
        Int32(_MLA_QK_NUM_MMA_D),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
    )
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            score_frag[0, mma_kv, reg_id] = Float32(score_frag[0, mma_kv, reg_id] + frag_rope[0, mma_kv, reg_id])

    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            row_slot = (reg_id % 4) // 2
            m_local = lane_group + Int32(8) * row_slot
            row_local = m_local // Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
            head_local = m_local - row_local * Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
            q_idx = row_base + row_local
            head_idx = head_base + head_local
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            token_idx = Int32(sTokenIdx[token_local])
            valid = token_local < tile_tokens
            if valid:
                valid = valid and token_idx >= Int32(0)
            if valid:
                valid = valid and token_idx < num_kv
            if valid:
                valid = valid and q_idx < num_rows
            if valid:
                valid = valid and head_idx < num_heads
            score_frag[0, mma_kv, reg_id] = (
                Float32(score_frag[0, mma_kv, reg_id] * sm_scale_log2)
                if valid
                else Float32(-Float32.inf)
            )
    cute.arch.sync_threads()


@cute.jit
def _prefill_mask_score_frag_by_token_mask(
    score_frag: cute.Tensor,
    sTokenMask: cute.Tensor,
    warp_q_slot: Int32,
    tile_tokens: Int32,
    lane: Int32,
):
    lane_pair_base = Int32(2) * (lane % Int32(4))
    row_bit = Int32(1) if warp_q_slot == Int32(0) else Int32(2)
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            valid = token_local < tile_tokens
            if valid:
                row_mask = Int32(sTokenMask[token_local])
                valid = row_mask == Int32(3) or row_mask == row_bit
            score_frag[0, mma_kv, reg_id] = (
                score_frag[0, mma_kv, reg_id] if valid else Float32(-Float32.inf)
            )


@cute.jit
def _prefill_rows16_mask_score_frag_by_token_mask(
    score_frag: cute.Tensor,
    sTokenMask: cute.Tensor,
    tile_tokens: Int32,
    lane: Int32,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            row_slot = (reg_id % 4) // 2
            row_local = lane_group + Int32(8) * row_slot
            row_bit = Int32(1) << row_local
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            valid = token_local < tile_tokens
            if valid:
                row_mask = Int32(sTokenMask[token_local])
                valid = (row_mask & row_bit) != Int32(0)
            score_frag[0, mma_kv, reg_id] = (
                score_frag[0, mma_kv, reg_id] if valid else Float32(-Float32.inf)
            )


@cute.jit
def _prefill_rows4_mask_score_frag_by_token_mask(
    score_frag: cute.Tensor,
    sTokenMask: cute.Tensor,
    tile_tokens: Int32,
    lane: Int32,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            row_slot = (reg_id % 4) // 2
            m_local = lane_group + Int32(8) * row_slot
            row_local = m_local // Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
            row_bit = Int32(1) << row_local
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            valid = token_local < tile_tokens
            if valid:
                row_mask = Int32(sTokenMask[token_local])
                valid = (row_mask & row_bit) != Int32(0)
            score_frag[0, mma_kv, reg_id] = (
                score_frag[0, mma_kv, reg_id] if valid else Float32(-Float32.inf)
            )


@cute.jit
def _prefill_rows16_store_output_group(
    out_tensor: cute.Tensor,
    o_frag: cute.Tensor,
    d_frag: cute.Tensor,
    row_base: Int32,
    head_idx: Int32,
    group_idx: Int32,
    lane: Int32,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    for row_slot in cutlass.range_constexpr(2):
        q_idx = row_base + lane_group + Int32(8) * row_slot
        if q_idx < Int32(out_tensor.shape[0]) and head_idx < Int32(out_tensor.shape[1]):
            reg_base = row_slot * 2
            inv_d = (
                Float32(0.0)
                if d_frag[0, row_slot] == Float32(0.0)
                else Float32(1.0) / Float32(d_frag[0, row_slot])
            )
            for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
                dim_base = group_idx * Int32(_MLA_GROUP_SIZE) + mma_d * Int32(16) + lane_pair_base
                out_tensor[q_idx, head_idx, dim_base + Int32(0)] = Float32(
                    o_frag[0, mma_d, reg_base + 0] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[q_idx, head_idx, dim_base + Int32(1)] = Float32(
                    o_frag[0, mma_d, reg_base + 1] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[q_idx, head_idx, dim_base + Int32(8)] = Float32(
                    o_frag[0, mma_d, reg_base + 4] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[q_idx, head_idx, dim_base + Int32(9)] = Float32(
                    o_frag[0, mma_d, reg_base + 5] * inv_d
                ).to(out_tensor.element_type)


@cute.jit
def _prefill_rows16_store_output_groups(
    out_tensor: cute.Tensor,
    o_frag0: cute.Tensor,
    o_frag1: cute.Tensor,
    o_frag2: cute.Tensor,
    o_frag3: cute.Tensor,
    o_frag4: cute.Tensor,
    o_frag5: cute.Tensor,
    o_frag6: cute.Tensor,
    o_frag_rope: cute.Tensor,
    d_frag: cute.Tensor,
    row_base: Int32,
    head_idx: Int32,
    lane: Int32,
):
    _prefill_rows16_store_output_group(out_tensor, o_frag0, d_frag, row_base, head_idx, Int32(0), lane)
    _prefill_rows16_store_output_group(out_tensor, o_frag1, d_frag, row_base, head_idx, Int32(1), lane)
    _prefill_rows16_store_output_group(out_tensor, o_frag2, d_frag, row_base, head_idx, Int32(2), lane)
    _prefill_rows16_store_output_group(out_tensor, o_frag3, d_frag, row_base, head_idx, Int32(3), lane)
    _prefill_rows16_store_output_group(out_tensor, o_frag4, d_frag, row_base, head_idx, Int32(4), lane)
    _prefill_rows16_store_output_group(out_tensor, o_frag5, d_frag, row_base, head_idx, Int32(5), lane)
    _prefill_rows16_store_output_group(out_tensor, o_frag6, d_frag, row_base, head_idx, Int32(6), lane)
    _prefill_rows16_store_output_group(out_tensor, o_frag_rope, d_frag, row_base, head_idx, Int32(7), lane)


@cute.jit
def _prefill_rows16_store_lse(
    lse_tensor: cute.Tensor,
    row_base: Int32,
    head_idx: Int32,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    lane: Int32,
):
    if lane % Int32(4) == Int32(0):
        lane_group = lane // Int32(4)
        for row_slot in cutlass.range_constexpr(2):
            q_idx = row_base + lane_group + Int32(8) * row_slot
            if q_idx < Int32(lse_tensor.shape[0]) and head_idx < Int32(lse_tensor.shape[1]):
                row_lse = Float32(-Float32.inf)
                if m_frag[0, row_slot] != -Float32.inf:
                    row_lse = Float32(m_frag[0, row_slot] + _log2_approx_ftz_f32(d_frag[0, row_slot]))
                lse_tensor[q_idx, head_idx] = row_lse


@cute.jit
def _prefill_rows4_heads4_store_output_group(
    out_tensor: cute.Tensor,
    o_frag: cute.Tensor,
    d_frag: cute.Tensor,
    row_base: Int32,
    head_base: Int32,
    group_idx: Int32,
    lane: Int32,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    for row_slot in cutlass.range_constexpr(2):
        m_local = lane_group + Int32(8) * row_slot
        row_local = m_local // Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
        head_local = m_local - row_local * Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
        q_idx = row_base + row_local
        head_idx = head_base + head_local
        if q_idx < Int32(out_tensor.shape[0]) and head_idx < Int32(out_tensor.shape[1]):
            reg_base = row_slot * 2
            inv_d = (
                Float32(0.0)
                if d_frag[0, row_slot] == Float32(0.0)
                else Float32(1.0) / Float32(d_frag[0, row_slot])
            )
            for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
                dim_base = group_idx * Int32(_MLA_GROUP_SIZE) + mma_d * Int32(16) + lane_pair_base
                out_tensor[q_idx, head_idx, dim_base + Int32(0)] = Float32(
                    o_frag[0, mma_d, reg_base + 0] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[q_idx, head_idx, dim_base + Int32(1)] = Float32(
                    o_frag[0, mma_d, reg_base + 1] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[q_idx, head_idx, dim_base + Int32(8)] = Float32(
                    o_frag[0, mma_d, reg_base + 4] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[q_idx, head_idx, dim_base + Int32(9)] = Float32(
                    o_frag[0, mma_d, reg_base + 5] * inv_d
                ).to(out_tensor.element_type)


@cute.jit
def _prefill_rows4_heads4_store_output_groups(
    out_tensor: cute.Tensor,
    o_frag0: cute.Tensor,
    o_frag1: cute.Tensor,
    o_frag2: cute.Tensor,
    o_frag3: cute.Tensor,
    o_frag4: cute.Tensor,
    o_frag5: cute.Tensor,
    o_frag6: cute.Tensor,
    o_frag_rope: cute.Tensor,
    d_frag: cute.Tensor,
    row_base: Int32,
    head_base: Int32,
    lane: Int32,
):
    _prefill_rows4_heads4_store_output_group(out_tensor, o_frag0, d_frag, row_base, head_base, Int32(0), lane)
    _prefill_rows4_heads4_store_output_group(out_tensor, o_frag1, d_frag, row_base, head_base, Int32(1), lane)
    _prefill_rows4_heads4_store_output_group(out_tensor, o_frag2, d_frag, row_base, head_base, Int32(2), lane)
    _prefill_rows4_heads4_store_output_group(out_tensor, o_frag3, d_frag, row_base, head_base, Int32(3), lane)
    _prefill_rows4_heads4_store_output_group(out_tensor, o_frag4, d_frag, row_base, head_base, Int32(4), lane)
    _prefill_rows4_heads4_store_output_group(out_tensor, o_frag5, d_frag, row_base, head_base, Int32(5), lane)
    _prefill_rows4_heads4_store_output_group(out_tensor, o_frag6, d_frag, row_base, head_base, Int32(6), lane)
    _prefill_rows4_heads4_store_output_group(out_tensor, o_frag_rope, d_frag, row_base, head_base, Int32(7), lane)


@cute.jit
def _prefill_rows4_heads4_store_lse(
    lse_tensor: cute.Tensor,
    row_base: Int32,
    head_base: Int32,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    lane: Int32,
):
    if lane % Int32(4) == Int32(0):
        lane_group = lane // Int32(4)
        for row_slot in cutlass.range_constexpr(2):
            m_local = lane_group + Int32(8) * row_slot
            row_local = m_local // Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
            head_local = m_local - row_local * Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
            q_idx = row_base + row_local
            head_idx = head_base + head_local
            if q_idx < Int32(lse_tensor.shape[0]) and head_idx < Int32(lse_tensor.shape[1]):
                row_lse = Float32(-Float32.inf)
                if m_frag[0, row_slot] != -Float32.inf:
                    row_lse = Float32(m_frag[0, row_slot] + _log2_approx_ftz_f32(d_frag[0, row_slot]))
                lse_tensor[q_idx, head_idx] = row_lse


@cute.jit
def _prefill_zero_output_groups(
    o_frag0: cute.Tensor,
    o_frag1: cute.Tensor,
    o_frag2: cute.Tensor,
    o_frag3: cute.Tensor,
    o_frag4: cute.Tensor,
    o_frag5: cute.Tensor,
    o_frag6: cute.Tensor,
    o_frag_rope: cute.Tensor,
):
    _zero_output_frag(o_frag0)
    _zero_output_frag(o_frag1)
    _zero_output_frag(o_frag2)
    _zero_output_frag(o_frag3)
    _zero_output_frag(o_frag4)
    _zero_output_frag(o_frag5)
    _zero_output_frag(o_frag6)
    _zero_output_frag(o_frag_rope)


@cute.jit
def _prefill_rescale_output_groups(
    o_frag0: cute.Tensor,
    o_frag1: cute.Tensor,
    o_frag2: cute.Tensor,
    o_frag3: cute.Tensor,
    o_frag4: cute.Tensor,
    o_frag5: cute.Tensor,
    o_frag6: cute.Tensor,
    o_frag_rope: cute.Tensor,
    o_rescale_frag: cute.Tensor,
):
    for row_slot in cutlass.range_constexpr(2):
        rs = Float32(o_rescale_frag[0, row_slot])
        reg_base = row_slot * 2
        for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
            o_frag0[0, mma_d, reg_base + 0] = Float32(o_frag0[0, mma_d, reg_base + 0] * rs)
            o_frag0[0, mma_d, reg_base + 1] = Float32(o_frag0[0, mma_d, reg_base + 1] * rs)
            o_frag0[0, mma_d, reg_base + 4] = Float32(o_frag0[0, mma_d, reg_base + 4] * rs)
            o_frag0[0, mma_d, reg_base + 5] = Float32(o_frag0[0, mma_d, reg_base + 5] * rs)
            o_frag1[0, mma_d, reg_base + 0] = Float32(o_frag1[0, mma_d, reg_base + 0] * rs)
            o_frag1[0, mma_d, reg_base + 1] = Float32(o_frag1[0, mma_d, reg_base + 1] * rs)
            o_frag1[0, mma_d, reg_base + 4] = Float32(o_frag1[0, mma_d, reg_base + 4] * rs)
            o_frag1[0, mma_d, reg_base + 5] = Float32(o_frag1[0, mma_d, reg_base + 5] * rs)
            o_frag2[0, mma_d, reg_base + 0] = Float32(o_frag2[0, mma_d, reg_base + 0] * rs)
            o_frag2[0, mma_d, reg_base + 1] = Float32(o_frag2[0, mma_d, reg_base + 1] * rs)
            o_frag2[0, mma_d, reg_base + 4] = Float32(o_frag2[0, mma_d, reg_base + 4] * rs)
            o_frag2[0, mma_d, reg_base + 5] = Float32(o_frag2[0, mma_d, reg_base + 5] * rs)
            o_frag3[0, mma_d, reg_base + 0] = Float32(o_frag3[0, mma_d, reg_base + 0] * rs)
            o_frag3[0, mma_d, reg_base + 1] = Float32(o_frag3[0, mma_d, reg_base + 1] * rs)
            o_frag3[0, mma_d, reg_base + 4] = Float32(o_frag3[0, mma_d, reg_base + 4] * rs)
            o_frag3[0, mma_d, reg_base + 5] = Float32(o_frag3[0, mma_d, reg_base + 5] * rs)
            o_frag4[0, mma_d, reg_base + 0] = Float32(o_frag4[0, mma_d, reg_base + 0] * rs)
            o_frag4[0, mma_d, reg_base + 1] = Float32(o_frag4[0, mma_d, reg_base + 1] * rs)
            o_frag4[0, mma_d, reg_base + 4] = Float32(o_frag4[0, mma_d, reg_base + 4] * rs)
            o_frag4[0, mma_d, reg_base + 5] = Float32(o_frag4[0, mma_d, reg_base + 5] * rs)
            o_frag5[0, mma_d, reg_base + 0] = Float32(o_frag5[0, mma_d, reg_base + 0] * rs)
            o_frag5[0, mma_d, reg_base + 1] = Float32(o_frag5[0, mma_d, reg_base + 1] * rs)
            o_frag5[0, mma_d, reg_base + 4] = Float32(o_frag5[0, mma_d, reg_base + 4] * rs)
            o_frag5[0, mma_d, reg_base + 5] = Float32(o_frag5[0, mma_d, reg_base + 5] * rs)
            o_frag6[0, mma_d, reg_base + 0] = Float32(o_frag6[0, mma_d, reg_base + 0] * rs)
            o_frag6[0, mma_d, reg_base + 1] = Float32(o_frag6[0, mma_d, reg_base + 1] * rs)
            o_frag6[0, mma_d, reg_base + 4] = Float32(o_frag6[0, mma_d, reg_base + 4] * rs)
            o_frag6[0, mma_d, reg_base + 5] = Float32(o_frag6[0, mma_d, reg_base + 5] * rs)
            o_frag_rope[0, mma_d, reg_base + 0] = Float32(o_frag_rope[0, mma_d, reg_base + 0] * rs)
            o_frag_rope[0, mma_d, reg_base + 1] = Float32(o_frag_rope[0, mma_d, reg_base + 1] * rs)
            o_frag_rope[0, mma_d, reg_base + 4] = Float32(o_frag_rope[0, mma_d, reg_base + 4] * rs)
            o_frag_rope[0, mma_d, reg_base + 5] = Float32(o_frag_rope[0, mma_d, reg_base + 5] * rs)


@cute.jit
def _prefill_process_token_table(
    token_table: cute.Tensor,
    token_counts: cute.Tensor,
    pair_idx: Int32,
    active_q_slot: Int32,
    warp_q_slot: Int32,
    kv_rows_u32: cute.Tensor,
    kv_scales: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    q_base_addr: Int32,
    kv_base_addr: Int32,
    head_tile_start: Int32,
    num_kv: Int32,
    num_heads: Int32,
    lane: Int32,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    o_rescale_frag: cute.Tensor,
    o_frag0: cute.Tensor,
    o_frag1: cute.Tensor,
    o_frag2: cute.Tensor,
    o_frag3: cute.Tensor,
    o_frag4: cute.Tensor,
    o_frag5: cute.Tensor,
    o_frag6: cute.Tensor,
    o_frag_rope: cute.Tensor,
):
    token_end = Int32(token_counts[pair_idx])
    if token_end < Int32(0):
        token_end = Int32(0)
    if token_end > Int32(token_table.shape[1]):
        token_end = Int32(token_table.shape[1])

    frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
    p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))

    token_base = Int32(0)
    while token_base < token_end:
        tile_end = cutlass.select_(
            token_base + Int32(_MLA_TOKEN_TILE) < token_end,
            token_base + Int32(_MLA_TOKEN_TILE),
            token_end,
        )
        if warp_q_slot == Int32(0):
            _prefill_stage_pair_token_indices(
                token_table,
                sTokenIdx,
                pair_idx,
                token_base,
                tile_end,
                lane,
            )
        cute.arch.sync_threads()
        if warp_q_slot == Int32(0):
            _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
            for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                group_idx = Int32(block_offset)
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_NOPE_U32_OFFSET)
                    + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                    Int32(_MLA_NOPE_GROUP_KV_VECS),
                    Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                    kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
            _stage_kv_u32_block_async(
                kv_rows_u32,
                sTokenIdx,
                Int32(_MLA_ROPE_U32_OFFSET),
                Int32(_MLA_ROPE_VECS),
                Int32(_MLA_ROPE_VECS),
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                num_kv,
                lane,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        score_frag = cute.make_rmem_tensor(frag_layout, Float32)
        _qk_compute_from_staged_data(
            score_frag,
            q_base_addr,
            kv_base_addr,
            kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
            sScale,
            sTokenIdx,
            head_tile_start,
            tile_end - token_base,
            Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
            num_heads,
            num_kv,
            lane,
        )
        _prefill_mask_score_frag_for_active_q_slot(
            score_frag,
            active_q_slot,
            warp_q_slot,
        )
        _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
        _prefill_rescale_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            o_rescale_frag,
        )
        p_frag = cute.make_rmem_tensor(p_layout, Uint32)
        _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
        _accumulate_pv_groups_from_p_frag_staged(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            p_frag,
            sScale,
            kv_base_addr,
            lane,
        )
        _literal_pv_mma_into_ofrag_bf16(
            o_frag_rope,
            p_frag,
            kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
            Int32(_MLA_ROPE_VECS),
            lane,
        )
        token_base = tile_end


@cute.jit
def _prefill_rows4_process_union_source(
    kv_rows_u32: cute.Tensor,
    kv_scales: cute.Tensor,
    union_indices: cute.Tensor,
    union_masks: cute.Tensor,
    union_counts: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sTokenMask: cute.Tensor,
    sScale: cute.Tensor,
    row_group_idx_i: Int32,
    q_base_addr: Int32,
    kv_base_addr: Int32,
    row_base: Int32,
    head_base: Int32,
    warp_head_pack: Int32,
    num_rows: Int32,
    num_heads: Int32,
    lane: Int32,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    o_rescale_frag: cute.Tensor,
    o_frag0: cute.Tensor,
    o_frag1: cute.Tensor,
    o_frag2: cute.Tensor,
    o_frag3: cute.Tensor,
    o_frag4: cute.Tensor,
    o_frag5: cute.Tensor,
    o_frag6: cute.Tensor,
    o_frag_rope: cute.Tensor,
):
    token_end = Int32(union_counts[row_group_idx_i])
    if token_end < Int32(0):
        token_end = Int32(0)
    if token_end > Int32(union_indices.shape[1]):
        token_end = Int32(union_indices.shape[1])

    frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
    p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
    num_kv = _page_major_num_tokens(kv_rows_u32)

    token_base = Int32(0)
    while token_base < token_end:
        tile_end = cutlass.select_(
            token_base + Int32(_MLA_TOKEN_TILE) < token_end,
            token_base + Int32(_MLA_TOKEN_TILE),
            token_end,
        )
        if warp_head_pack == Int32(0):
            _prefill_stage_pair_union_tokens(
                union_indices,
                union_masks,
                sTokenIdx,
                sTokenMask,
                row_group_idx_i,
                token_base,
                tile_end,
                lane,
            )
        cute.arch.sync_threads()
        if warp_head_pack == Int32(0):
            _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
            for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                group_idx = Int32(block_offset)
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_NOPE_U32_OFFSET)
                    + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                    Int32(_MLA_NOPE_GROUP_KV_VECS),
                    Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                    kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
            _stage_kv_u32_block_async(
                kv_rows_u32,
                sTokenIdx,
                Int32(_MLA_ROPE_U32_OFFSET),
                Int32(_MLA_ROPE_VECS),
                Int32(_MLA_ROPE_VECS),
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                num_kv,
                lane,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        score_frag = cute.make_rmem_tensor(frag_layout, Float32)
        _prefill_qk_compute_rows4_heads4_from_staged_data(
            score_frag,
            q_base_addr,
            kv_base_addr,
            kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
            sScale,
            sTokenIdx,
            row_base,
            head_base,
            tile_end - token_base,
            Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
            num_rows,
            num_heads,
            num_kv,
            lane,
        )
        _prefill_rows4_mask_score_frag_by_token_mask(
            score_frag,
            sTokenMask,
            tile_end - token_base,
            lane,
        )
        _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
        _prefill_rescale_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            o_rescale_frag,
        )
        p_frag = cute.make_rmem_tensor(p_layout, Uint32)
        _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
        _accumulate_pv_groups_from_p_frag_staged(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            p_frag,
            sScale,
            kv_base_addr,
            lane,
        )
        _literal_pv_mma_into_ofrag_bf16(
            o_frag_rope,
            p_frag,
            kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
            Int32(_MLA_ROPE_VECS),
            lane,
        )
        token_base = tile_end


class SparseMLAPrefillPairReuseKernel:
    """Two-query-row CTA prefill prototype with pairwise K/V staging reuse."""

    def __init__(self, head_tiles: int):
        self.head_tiles = int(head_tiles)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        page_table_1: cute.Tensor,
        active_token_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_rows_u32,
            kv_scales,
            page_table_1,
            active_token_counts,
            output,
            lse_output,
        ).launch(
            grid=(output.shape[0] // _PREFILL_Q_TILE, self.head_tiles, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_Q_TILE, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        page_table_1: cute.Tensor,
        active_token_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_q_slot, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_q_slot = Int32(warp_q_slot)
        pair_idx, head_tile_idx, _ = cute.arch.block_idx()
        pair_base = Int32(pair_idx * _PREFILL_Q_TILE)
        q_idx = pair_base + warp_q_slot
        head_tile_start = Int32(head_tile_idx * _MLA_HEADS_PER_TILE)
        token_end = _clamp_active_token_count(
            active_token_counts,
            pair_base,
            Int32(page_table_1.shape[1]),
        )
        num_kv = _page_major_num_tokens(kv_rows_u32)
        num_heads = Int32(q_u32.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_q_slot * Int32(_MLA_Q_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
        p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _pipeline_stage_q_async(q_u32, q_base_addr, q_idx, head_tile_start, lane)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        token_base = Int32(0)
        while token_base < token_end:
            tile_end = cutlass.select_(
                token_base + Int32(_MLA_TOKEN_TILE) < token_end,
                token_base + Int32(_MLA_TOKEN_TILE),
                token_end,
            )
            if warp_q_slot == Int32(0):
                _stage_token_indices(
                    page_table_1,
                    sTokenIdx,
                    pair_base,
                    token_base,
                    tile_end,
                    lane,
                )
            cute.arch.sync_threads()
            if warp_q_slot == Int32(0):
                _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
                for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                    group_idx = Int32(block_offset)
                    _stage_kv_u32_block_async(
                        kv_rows_u32,
                        sTokenIdx,
                        Int32(_MLA_NOPE_U32_OFFSET)
                        + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                        Int32(_MLA_NOPE_GROUP_KV_VECS),
                        Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                        kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                        num_kv,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_ROPE_U32_OFFSET),
                    Int32(_MLA_ROPE_VECS),
                    Int32(_MLA_ROPE_VECS),
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            score_frag = cute.make_rmem_tensor(frag_layout, Float32)
            _qk_compute_from_staged_data(
                score_frag,
                q_base_addr,
                kv_base_addr,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                sScale,
                sTokenIdx,
                head_tile_start,
                tile_end - token_base,
                Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
                num_heads,
                num_kv,
                lane,
            )
            _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
            _prefill_rescale_output_groups(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                o_frag_rope,
                o_rescale_frag,
            )
            p_frag = cute.make_rmem_tensor(p_layout, Uint32)
            _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
            _accumulate_pv_groups_from_p_frag_staged(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                p_frag,
                sScale,
                kv_base_addr,
                lane,
            )
            _literal_pv_mma_into_ofrag_bf16(
                o_frag_rope,
                p_frag,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                Int32(_MLA_ROPE_VECS),
                lane,
            )
            token_base = tile_end

        _store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            q_idx,
            head_tile_start,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _store_partial_lse(lse_output, q_idx, head_tile_start, m_frag, d_frag, lane)


class SparseMLAPrefillPairIntersectionKernel:
    """Two-query-row CTA prefill kernel with compact common/residual token lists."""

    def __init__(self, head_tiles: int):
        self.head_tiles = int(head_tiles)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        common_indices: cute.Tensor,
        common_counts: cute.Tensor,
        residual0_indices: cute.Tensor,
        residual0_counts: cute.Tensor,
        residual1_indices: cute.Tensor,
        residual1_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_rows_u32,
            kv_scales,
            common_indices,
            common_counts,
            residual0_indices,
            residual0_counts,
            residual1_indices,
            residual1_counts,
            output,
            lse_output,
        ).launch(
            grid=(output.shape[0] // _PREFILL_Q_TILE, self.head_tiles, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_Q_TILE, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        common_indices: cute.Tensor,
        common_counts: cute.Tensor,
        residual0_indices: cute.Tensor,
        residual0_counts: cute.Tensor,
        residual1_indices: cute.Tensor,
        residual1_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_q_slot, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_q_slot = Int32(warp_q_slot)
        pair_idx, head_tile_idx, _ = cute.arch.block_idx()
        pair_idx_i = Int32(pair_idx)
        pair_base = Int32(pair_idx * _PREFILL_Q_TILE)
        q_idx = pair_base + warp_q_slot
        head_tile_start = Int32(head_tile_idx * _MLA_HEADS_PER_TILE)
        num_kv = _page_major_num_tokens(kv_rows_u32)
        num_heads = Int32(q_u32.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_q_slot * Int32(_MLA_Q_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _pipeline_stage_q_async(q_u32, q_base_addr, q_idx, head_tile_start, lane)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        _prefill_process_token_table(
            common_indices,
            common_counts,
            pair_idx_i,
            Int32(_PREFILL_ACTIVE_ALL),
            warp_q_slot,
            kv_rows_u32,
            kv_scales,
            sTokenIdx,
            sScale,
            q_base_addr,
            kv_base_addr,
            head_tile_start,
            num_kv,
            num_heads,
            lane,
            m_frag,
            d_frag,
            o_rescale_frag,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )
        _prefill_process_token_table(
            residual0_indices,
            residual0_counts,
            pair_idx_i,
            Int32(0),
            warp_q_slot,
            kv_rows_u32,
            kv_scales,
            sTokenIdx,
            sScale,
            q_base_addr,
            kv_base_addr,
            head_tile_start,
            num_kv,
            num_heads,
            lane,
            m_frag,
            d_frag,
            o_rescale_frag,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )
        _prefill_process_token_table(
            residual1_indices,
            residual1_counts,
            pair_idx_i,
            Int32(1),
            warp_q_slot,
            kv_rows_u32,
            kv_scales,
            sTokenIdx,
            sScale,
            q_base_addr,
            kv_base_addr,
            head_tile_start,
            num_kv,
            num_heads,
            lane,
            m_frag,
            d_frag,
            o_rescale_frag,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            q_idx,
            head_tile_start,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _store_partial_lse(lse_output, q_idx, head_tile_start, m_frag, d_frag, lane)


class SparseMLAPrefillPairUnionKernel:
    """Two-query-row CTA prefill kernel over one compact union token list."""

    def __init__(self, head_tiles: int):
        self.head_tiles = int(head_tiles)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        union_indices: cute.Tensor,
        union_masks: cute.Tensor,
        union_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_rows_u32,
            kv_scales,
            union_indices,
            union_masks,
            union_counts,
            output,
            lse_output,
        ).launch(
            grid=(output.shape[0] // _PREFILL_Q_TILE, self.head_tiles, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_Q_TILE, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        union_indices: cute.Tensor,
        union_masks: cute.Tensor,
        union_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_q_slot, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_q_slot = Int32(warp_q_slot)
        pair_idx, head_tile_idx, _ = cute.arch.block_idx()
        pair_idx_i = Int32(pair_idx)
        pair_base = Int32(pair_idx * _PREFILL_Q_TILE)
        q_idx = pair_base + warp_q_slot
        head_tile_start = Int32(head_tile_idx * _MLA_HEADS_PER_TILE)
        num_kv = _page_major_num_tokens(kv_rows_u32)
        num_heads = Int32(q_u32.shape[1])
        token_end = Int32(union_counts[pair_idx_i])
        if token_end < Int32(0):
            token_end = Int32(0)
        if token_end > Int32(union_indices.shape[1]):
            token_end = Int32(union_indices.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sTokenMask = storage.token_mask.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_q_slot * Int32(_MLA_Q_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
        p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _pipeline_stage_q_async(q_u32, q_base_addr, q_idx, head_tile_start, lane)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        token_base = Int32(0)
        while token_base < token_end:
            tile_end = cutlass.select_(
                token_base + Int32(_MLA_TOKEN_TILE) < token_end,
                token_base + Int32(_MLA_TOKEN_TILE),
                token_end,
            )
            if warp_q_slot == Int32(0):
                _prefill_stage_pair_union_tokens(
                    union_indices,
                    union_masks,
                    sTokenIdx,
                    sTokenMask,
                    pair_idx_i,
                    token_base,
                    tile_end,
                    lane,
                )
            cute.arch.sync_threads()
            if warp_q_slot == Int32(0):
                _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
                for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                    group_idx = Int32(block_offset)
                    _stage_kv_u32_block_async(
                        kv_rows_u32,
                        sTokenIdx,
                        Int32(_MLA_NOPE_U32_OFFSET)
                        + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                        Int32(_MLA_NOPE_GROUP_KV_VECS),
                        Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                        kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                        num_kv,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_ROPE_U32_OFFSET),
                    Int32(_MLA_ROPE_VECS),
                    Int32(_MLA_ROPE_VECS),
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            score_frag = cute.make_rmem_tensor(frag_layout, Float32)
            _qk_compute_from_staged_data(
                score_frag,
                q_base_addr,
                kv_base_addr,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                sScale,
                sTokenIdx,
                head_tile_start,
                tile_end - token_base,
                Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
                num_heads,
                num_kv,
                lane,
            )
            _prefill_mask_score_frag_by_token_mask(
                score_frag,
                sTokenMask,
                warp_q_slot,
                tile_end - token_base,
                lane,
            )
            _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
            _prefill_rescale_output_groups(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                o_frag_rope,
                o_rescale_frag,
            )
            p_frag = cute.make_rmem_tensor(p_layout, Uint32)
            _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
            _accumulate_pv_groups_from_p_frag_staged(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                p_frag,
                sScale,
                kv_base_addr,
                lane,
            )
            _literal_pv_mma_into_ofrag_bf16(
                o_frag_rope,
                p_frag,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                Int32(_MLA_ROPE_VECS),
                lane,
            )
            token_base = tile_end

        _store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            q_idx,
            head_tile_start,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _store_partial_lse(lse_output, q_idx, head_tile_start, m_frag, d_frag, lane)


class SparseMLAPrefillRows16Heads4ExactKernel:
    """Experimental multi-Q CTA for row groups with identical sparse indices.

    CTA shape: 16 query rows x 4 heads, implemented as four warps.  Each warp
    owns one head and uses the MMA M dimension for 16 query rows.  K/V staging
    is shared across the four heads.  This is intentionally exact-only for row
    groups whose 16 sparse lists are identical; it is not wired into serving.
    """

    def __init__(self, head_groups: int):
        self.head_groups = int(head_groups)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        page_table_1: cute.Tensor,
        active_token_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_rows_u32,
            kv_scales,
            page_table_1,
            active_token_counts,
            output,
            lse_output,
        ).launch(
            grid=(_ceil_div(output.shape[0], _PREFILL_MULTI_Q_ROWS), self.head_groups, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_MULTI_Q_HEADS, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        page_table_1: cute.Tensor,
        active_token_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_head_slot, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_head_slot = Int32(warp_head_slot)
        row_group_idx, head_group_idx, _ = cute.arch.block_idx()
        row_base = Int32(row_group_idx * _PREFILL_MULTI_Q_ROWS)
        head_idx = Int32(head_group_idx * _PREFILL_MULTI_Q_HEADS) + warp_head_slot
        token_end = _clamp_active_token_count(
            active_token_counts,
            row_base,
            Int32(page_table_1.shape[1]),
        )
        num_kv = _page_major_num_tokens(kv_rows_u32)
        num_rows = Int32(q_u32.shape[0])
        num_heads = Int32(q_u32.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_multiq_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_head_slot * Int32(_MLA_Q_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
        p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _prefill_pipeline_stage_q_rows_one_head_async(
            q_u32,
            q_base_addr,
            row_base,
            head_idx,
            lane,
        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        token_base = Int32(0)
        while token_base < token_end:
            tile_end = cutlass.select_(
                token_base + Int32(_MLA_TOKEN_TILE) < token_end,
                token_base + Int32(_MLA_TOKEN_TILE),
                token_end,
            )
            if warp_head_slot == Int32(0):
                _stage_token_indices(
                    page_table_1,
                    sTokenIdx,
                    row_base,
                    token_base,
                    tile_end,
                    lane,
                )
            cute.arch.sync_threads()
            if warp_head_slot == Int32(0):
                _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
                for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                    group_idx = Int32(block_offset)
                    _stage_kv_u32_block_async(
                        kv_rows_u32,
                        sTokenIdx,
                        Int32(_MLA_NOPE_U32_OFFSET)
                        + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                        Int32(_MLA_NOPE_GROUP_KV_VECS),
                        Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                        kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                        num_kv,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_ROPE_U32_OFFSET),
                    Int32(_MLA_ROPE_VECS),
                    Int32(_MLA_ROPE_VECS),
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            score_frag = cute.make_rmem_tensor(frag_layout, Float32)
            _prefill_qk_compute_rows16_one_head_from_staged_data(
                score_frag,
                q_base_addr,
                kv_base_addr,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                sScale,
                sTokenIdx,
                row_base,
                head_idx,
                tile_end - token_base,
                Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
                num_rows,
                num_heads,
                num_kv,
                lane,
            )
            _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
            _prefill_rescale_output_groups(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                o_frag_rope,
                o_rescale_frag,
            )
            p_frag = cute.make_rmem_tensor(p_layout, Uint32)
            _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
            _accumulate_pv_groups_from_p_frag_staged(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                p_frag,
                sScale,
                kv_base_addr,
                lane,
            )
            _literal_pv_mma_into_ofrag_bf16(
                o_frag_rope,
                p_frag,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                Int32(_MLA_ROPE_VECS),
                lane,
            )
            token_base = tile_end

        _prefill_rows16_store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            row_base,
            head_idx,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _prefill_rows16_store_lse(lse_output, row_base, head_idx, m_frag, d_frag, lane)


class SparseMLAPrefillRows16Heads4UnionKernel:
    """Exact multi-Q CTA over a rows16 sparse-token union table.

    The row mask is a 16-bit int32 where bit i means union token is active for
    row_base + i.  This keeps K/V staging shared across the row group while
    preserving independent online-softmax state per query row.
    """

    def __init__(self, head_groups: int):
        self.head_groups = int(head_groups)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        union_indices: cute.Tensor,
        union_masks: cute.Tensor,
        union_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_rows_u32,
            kv_scales,
            union_indices,
            union_masks,
            union_counts,
            output,
            lse_output,
        ).launch(
            grid=(_ceil_div(output.shape[0], _PREFILL_MULTI_Q_ROWS), self.head_groups, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_MULTI_Q_HEADS, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        union_indices: cute.Tensor,
        union_masks: cute.Tensor,
        union_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_head_slot, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_head_slot = Int32(warp_head_slot)
        row_group_idx, head_group_idx, _ = cute.arch.block_idx()
        row_group_idx_i = Int32(row_group_idx)
        row_base = Int32(row_group_idx * _PREFILL_MULTI_Q_ROWS)
        head_idx = Int32(head_group_idx * _PREFILL_MULTI_Q_HEADS) + warp_head_slot
        token_end = Int32(union_counts[row_group_idx_i])
        if token_end < Int32(0):
            token_end = Int32(0)
        if token_end > Int32(union_indices.shape[1]):
            token_end = Int32(union_indices.shape[1])
        num_kv = _page_major_num_tokens(kv_rows_u32)
        num_rows = Int32(q_u32.shape[0])
        num_heads = Int32(q_u32.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_multiq_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sTokenMask = storage.token_mask.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_head_slot * Int32(_MLA_Q_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
        p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _prefill_pipeline_stage_q_rows_one_head_async(
            q_u32,
            q_base_addr,
            row_base,
            head_idx,
            lane,
        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        token_base = Int32(0)
        while token_base < token_end:
            tile_end = cutlass.select_(
                token_base + Int32(_MLA_TOKEN_TILE) < token_end,
                token_base + Int32(_MLA_TOKEN_TILE),
                token_end,
            )
            if warp_head_slot == Int32(0):
                _prefill_stage_pair_union_tokens(
                    union_indices,
                    union_masks,
                    sTokenIdx,
                    sTokenMask,
                    row_group_idx_i,
                    token_base,
                    tile_end,
                    lane,
                )
            cute.arch.sync_threads()
            if warp_head_slot == Int32(0):
                _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
                for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                    group_idx = Int32(block_offset)
                    _stage_kv_u32_block_async(
                        kv_rows_u32,
                        sTokenIdx,
                        Int32(_MLA_NOPE_U32_OFFSET)
                        + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                        Int32(_MLA_NOPE_GROUP_KV_VECS),
                        Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                        kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                        num_kv,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_ROPE_U32_OFFSET),
                    Int32(_MLA_ROPE_VECS),
                    Int32(_MLA_ROPE_VECS),
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            score_frag = cute.make_rmem_tensor(frag_layout, Float32)
            _prefill_qk_compute_rows16_one_head_from_staged_data(
                score_frag,
                q_base_addr,
                kv_base_addr,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                sScale,
                sTokenIdx,
                row_base,
                head_idx,
                tile_end - token_base,
                Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
                num_rows,
                num_heads,
                num_kv,
                lane,
            )
            _prefill_rows16_mask_score_frag_by_token_mask(
                score_frag,
                sTokenMask,
                tile_end - token_base,
                lane,
            )
            _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
            _prefill_rescale_output_groups(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                o_frag_rope,
                o_rescale_frag,
            )
            p_frag = cute.make_rmem_tensor(p_layout, Uint32)
            _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
            _accumulate_pv_groups_from_p_frag_staged(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                p_frag,
                sScale,
                kv_base_addr,
                lane,
            )
            _literal_pv_mma_into_ofrag_bf16(
                o_frag_rope,
                p_frag,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                Int32(_MLA_ROPE_VECS),
                lane,
            )
            token_base = tile_end

        _prefill_rows16_store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            row_base,
            head_idx,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _prefill_rows16_store_lse(lse_output, row_base, head_idx, m_frag, d_frag, lane)


class SparseMLAPrefillRows16Heads4CommonKernel:
    """Rows16 x heads4 kernel for tokens common to every row in the group.

    Unlike the union-mask kernel, this path assumes every token in
    ``common_indices[group]`` is active for all 16 query rows.  That removes the
    per-score row-mask load/check from the hot loop and is the right primitive
    for live DSv4 extra-tier common pages.
    """

    def __init__(self, head_groups: int):
        self.head_groups = int(head_groups)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        common_indices: cute.Tensor,
        common_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_rows_u32,
            kv_scales,
            common_indices,
            common_counts,
            output,
            lse_output,
        ).launch(
            grid=(_ceil_div(output.shape[0], _PREFILL_MULTI_Q_ROWS), self.head_groups, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_MULTI_Q_HEADS, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        common_indices: cute.Tensor,
        common_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_head_slot, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_head_slot = Int32(warp_head_slot)
        row_group_idx, head_group_idx, _ = cute.arch.block_idx()
        row_group_idx_i = Int32(row_group_idx)
        row_base = Int32(row_group_idx * _PREFILL_MULTI_Q_ROWS)
        head_idx = Int32(head_group_idx * _PREFILL_MULTI_Q_HEADS) + warp_head_slot
        token_end = Int32(common_counts[row_group_idx_i])
        if token_end < Int32(0):
            token_end = Int32(0)
        if token_end > Int32(common_indices.shape[1]):
            token_end = Int32(common_indices.shape[1])
        num_kv = _page_major_num_tokens(kv_rows_u32)
        num_rows = Int32(q_u32.shape[0])
        num_heads = Int32(q_u32.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_multiq_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_head_slot * Int32(_MLA_Q_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
        p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _prefill_pipeline_stage_q_rows_one_head_async(
            q_u32,
            q_base_addr,
            row_base,
            head_idx,
            lane,
        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        token_base = Int32(0)
        while token_base < token_end:
            tile_end = cutlass.select_(
                token_base + Int32(_MLA_TOKEN_TILE) < token_end,
                token_base + Int32(_MLA_TOKEN_TILE),
                token_end,
            )
            if warp_head_slot == Int32(0):
                _prefill_stage_pair_token_indices(
                    common_indices,
                    sTokenIdx,
                    row_group_idx_i,
                    token_base,
                    tile_end,
                    lane,
                )
            cute.arch.sync_threads()
            if warp_head_slot == Int32(0):
                _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
                for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                    group_idx = Int32(block_offset)
                    _stage_kv_u32_block_async(
                        kv_rows_u32,
                        sTokenIdx,
                        Int32(_MLA_NOPE_U32_OFFSET)
                        + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                        Int32(_MLA_NOPE_GROUP_KV_VECS),
                        Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                        kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                        num_kv,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_ROPE_U32_OFFSET),
                    Int32(_MLA_ROPE_VECS),
                    Int32(_MLA_ROPE_VECS),
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            score_frag = cute.make_rmem_tensor(frag_layout, Float32)
            _prefill_qk_compute_rows16_one_head_from_staged_data(
                score_frag,
                q_base_addr,
                kv_base_addr,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                sScale,
                sTokenIdx,
                row_base,
                head_idx,
                tile_end - token_base,
                Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
                num_rows,
                num_heads,
                num_kv,
                lane,
            )
            _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
            _prefill_rescale_output_groups(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                o_frag_rope,
                o_rescale_frag,
            )
            p_frag = cute.make_rmem_tensor(p_layout, Uint32)
            _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
            _accumulate_pv_groups_from_p_frag_staged(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                p_frag,
                sScale,
                kv_base_addr,
                lane,
            )
            _literal_pv_mma_into_ofrag_bf16(
                o_frag_rope,
                p_frag,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                Int32(_MLA_ROPE_VECS),
                lane,
            )
            token_base = tile_end

        _prefill_rows16_store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            row_base,
            head_idx,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _prefill_rows16_store_lse(lse_output, row_base, head_idx, m_frag, d_frag, lane)


class SparseMLAPrefillRows16Heads4CommonStreamQKernel:
    """Rows16 common-token kernel with streaming Q staging.

    This trades repeated L2-resident Q loads for much lower shared-memory use
    (`~41 KB` instead of `~97 KB`), allowing more resident CTAs on SM120.
    """

    def __init__(self, head_groups: int):
        self.head_groups = int(head_groups)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        common_indices: cute.Tensor,
        common_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_rows_u32,
            kv_scales,
            common_indices,
            common_counts,
            output,
            lse_output,
        ).launch(
            grid=(_ceil_div(output.shape[0], _PREFILL_MULTI_Q_ROWS), self.head_groups, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_MULTI_Q_HEADS, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        common_indices: cute.Tensor,
        common_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_head_slot, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_head_slot = Int32(warp_head_slot)
        row_group_idx, head_group_idx, _ = cute.arch.block_idx()
        row_group_idx_i = Int32(row_group_idx)
        row_base = Int32(row_group_idx * _PREFILL_MULTI_Q_ROWS)
        head_idx = Int32(head_group_idx * _PREFILL_MULTI_Q_HEADS) + warp_head_slot
        token_end = Int32(common_counts[row_group_idx_i])
        if token_end < Int32(0):
            token_end = Int32(0)
        if token_end > Int32(common_indices.shape[1]):
            token_end = Int32(common_indices.shape[1])
        num_kv = _page_major_num_tokens(kv_rows_u32)
        num_rows = Int32(q_u32.shape[0])
        num_heads = Int32(q_u32.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_multiq_stream_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_head_slot * Int32(_MLA_Q_NOPE_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
        p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        token_base = Int32(0)
        while token_base < token_end:
            tile_end = cutlass.select_(
                token_base + Int32(_MLA_TOKEN_TILE) < token_end,
                token_base + Int32(_MLA_TOKEN_TILE),
                token_end,
            )
            if warp_head_slot == Int32(0):
                _prefill_stage_pair_token_indices(
                    common_indices,
                    sTokenIdx,
                    row_group_idx_i,
                    token_base,
                    tile_end,
                    lane,
                )
            cute.arch.sync_threads()
            if warp_head_slot == Int32(0):
                _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
                for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                    group_idx = Int32(block_offset)
                    _stage_kv_u32_block_async(
                        kv_rows_u32,
                        sTokenIdx,
                        Int32(_MLA_NOPE_U32_OFFSET)
                        + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                        Int32(_MLA_NOPE_GROUP_KV_VECS),
                        Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                        kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                        num_kv,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_ROPE_U32_OFFSET),
                    Int32(_MLA_ROPE_VECS),
                    Int32(_MLA_ROPE_VECS),
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            score_frag = cute.make_rmem_tensor(frag_layout, Float32)
            _prefill_qk_compute_rows16_one_head_stream_q_from_staged_kv(
                score_frag,
                q_u32,
                q_base_addr,
                kv_base_addr,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                sScale,
                sTokenIdx,
                row_base,
                head_idx,
                tile_end - token_base,
                Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
                num_rows,
                num_heads,
                num_kv,
                lane,
            )
            _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
            _prefill_rescale_output_groups(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                o_frag_rope,
                o_rescale_frag,
            )
            p_frag = cute.make_rmem_tensor(p_layout, Uint32)
            _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
            _accumulate_pv_groups_from_p_frag_staged(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                p_frag,
                sScale,
                kv_base_addr,
                lane,
            )
            _literal_pv_mma_into_ofrag_bf16(
                o_frag_rope,
                p_frag,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                Int32(_MLA_ROPE_VECS),
                lane,
            )
            token_base = tile_end

        _prefill_rows16_store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            row_base,
            head_idx,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _prefill_rows16_store_lse(lse_output, row_base, head_idx, m_frag, d_frag, lane)


@cute.jit
def _prefill_rows16_process_common_stream_q_source(
    q_u32: cute.Tensor,
    kv_rows_u32: cute.Tensor,
    kv_scales: cute.Tensor,
    common_indices: cute.Tensor,
    common_counts: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    row_group_idx_i: Int32,
    q_base_addr: Int32,
    kv_base_addr: Int32,
    row_base: Int32,
    head_idx: Int32,
    num_rows: Int32,
    num_heads: Int32,
    lane: Int32,
    warp_head_slot: Int32,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    o_rescale_frag: cute.Tensor,
    o_frag0: cute.Tensor,
    o_frag1: cute.Tensor,
    o_frag2: cute.Tensor,
    o_frag3: cute.Tensor,
    o_frag4: cute.Tensor,
    o_frag5: cute.Tensor,
    o_frag6: cute.Tensor,
    o_frag_rope: cute.Tensor,
):
    token_end = Int32(common_counts[row_group_idx_i])
    if token_end < Int32(0):
        token_end = Int32(0)
    if token_end > Int32(common_indices.shape[1]):
        token_end = Int32(common_indices.shape[1])

    frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
    p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
    num_kv = _page_major_num_tokens(kv_rows_u32)

    token_base = Int32(0)
    while token_base < token_end:
        tile_end = cutlass.select_(
            token_base + Int32(_MLA_TOKEN_TILE) < token_end,
            token_base + Int32(_MLA_TOKEN_TILE),
            token_end,
        )
        if warp_head_slot == Int32(0):
            _prefill_stage_pair_token_indices(
                common_indices,
                sTokenIdx,
                row_group_idx_i,
                token_base,
                tile_end,
                lane,
            )
        cute.arch.sync_threads()
        if warp_head_slot == Int32(0):
            _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
            for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                group_idx = Int32(block_offset)
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_NOPE_U32_OFFSET)
                    + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                    Int32(_MLA_NOPE_GROUP_KV_VECS),
                    Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                    kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
            _stage_kv_u32_block_async(
                kv_rows_u32,
                sTokenIdx,
                Int32(_MLA_ROPE_U32_OFFSET),
                Int32(_MLA_ROPE_VECS),
                Int32(_MLA_ROPE_VECS),
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                num_kv,
                lane,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        score_frag = cute.make_rmem_tensor(frag_layout, Float32)
        _prefill_qk_compute_rows16_one_head_stream_q_from_staged_kv(
            score_frag,
            q_u32,
            q_base_addr,
            kv_base_addr,
            kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
            sScale,
            sTokenIdx,
            row_base,
            head_idx,
            tile_end - token_base,
            Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
            num_rows,
            num_heads,
            num_kv,
            lane,
        )
        _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
        _prefill_rescale_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            o_rescale_frag,
        )
        p_frag = cute.make_rmem_tensor(p_layout, Uint32)
        _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
        _accumulate_pv_groups_from_p_frag_staged(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            p_frag,
            sScale,
            kv_base_addr,
            lane,
        )
        _literal_pv_mma_into_ofrag_bf16(
            o_frag_rope,
            p_frag,
            kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
            Int32(_MLA_ROPE_VECS),
            lane,
        )
        token_base = tile_end


class SparseMLAPrefillRows16Heads4CommonTwoSourceStreamQKernel:
    """Rows16 common-token stream-Q kernel over two KV caches."""

    def __init__(self, head_groups: int):
        self.head_groups = int(head_groups)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv0_rows_u32: cute.Tensor,
        kv0_scales: cute.Tensor,
        common0_indices: cute.Tensor,
        common0_counts: cute.Tensor,
        kv1_rows_u32: cute.Tensor,
        kv1_scales: cute.Tensor,
        common1_indices: cute.Tensor,
        common1_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv0_rows_u32,
            kv0_scales,
            common0_indices,
            common0_counts,
            kv1_rows_u32,
            kv1_scales,
            common1_indices,
            common1_counts,
            output,
            lse_output,
        ).launch(
            grid=(_ceil_div(output.shape[0], _PREFILL_MULTI_Q_ROWS), self.head_groups, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_MULTI_Q_HEADS, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv0_rows_u32: cute.Tensor,
        kv0_scales: cute.Tensor,
        common0_indices: cute.Tensor,
        common0_counts: cute.Tensor,
        kv1_rows_u32: cute.Tensor,
        kv1_scales: cute.Tensor,
        common1_indices: cute.Tensor,
        common1_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_head_slot, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_head_slot = Int32(warp_head_slot)
        row_group_idx, head_group_idx, _ = cute.arch.block_idx()
        row_group_idx_i = Int32(row_group_idx)
        row_base = Int32(row_group_idx * _PREFILL_MULTI_Q_ROWS)
        head_idx = Int32(head_group_idx * _PREFILL_MULTI_Q_HEADS) + warp_head_slot
        num_rows = Int32(q_u32.shape[0])
        num_heads = Int32(q_u32.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_multiq_stream_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_head_slot * Int32(_MLA_Q_NOPE_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _prefill_rows16_process_common_stream_q_source(
            q_u32,
            kv0_rows_u32,
            kv0_scales,
            common0_indices,
            common0_counts,
            sTokenIdx,
            sScale,
            row_group_idx_i,
            q_base_addr,
            kv_base_addr,
            row_base,
            head_idx,
            num_rows,
            num_heads,
            lane,
            warp_head_slot,
            m_frag,
            d_frag,
            o_rescale_frag,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )
        _prefill_rows16_process_common_stream_q_source(
            q_u32,
            kv1_rows_u32,
            kv1_scales,
            common1_indices,
            common1_counts,
            sTokenIdx,
            sScale,
            row_group_idx_i,
            q_base_addr,
            kv_base_addr,
            row_base,
            head_idx,
            num_rows,
            num_heads,
            lane,
            warp_head_slot,
            m_frag,
            d_frag,
            o_rescale_frag,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _prefill_rows16_store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            row_base,
            head_idx,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _prefill_rows16_store_lse(lse_output, row_base, head_idx, m_frag, d_frag, lane)


class SparseMLAPrefillRows4Heads16UnionKernel:
    """Exact multi-Q CTA over a rows4 sparse-token union table.

    CTA shape: 4 query rows x 16 heads.  Each of four warps owns a 4-head
    slice and packs the 4 rows x 4 heads into the MMA M dimension.  This keeps
    row-union growth much lower than the rows16 variant while preserving the
    same 4x CTA reduction versus the one-row baseline.
    """

    def __init__(self, head_tiles: int):
        self.head_tiles = int(head_tiles)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        union_indices: cute.Tensor,
        union_masks: cute.Tensor,
        union_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_rows_u32,
            kv_scales,
            union_indices,
            union_masks,
            union_counts,
            output,
            lse_output,
        ).launch(
            grid=(_ceil_div(output.shape[0], _PREFILL_MULTI_Q4_ROWS), self.head_tiles, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_MULTI_Q_HEADS, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        union_indices: cute.Tensor,
        union_masks: cute.Tensor,
        union_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_head_pack, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_head_pack = Int32(warp_head_pack)
        row_group_idx, head_tile_idx, _ = cute.arch.block_idx()
        row_group_idx_i = Int32(row_group_idx)
        row_base = Int32(row_group_idx * _PREFILL_MULTI_Q4_ROWS)
        head_base = Int32(head_tile_idx * _PREFILL_MULTI_Q4_HEADS) + warp_head_pack * Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
        token_end = Int32(union_counts[row_group_idx_i])
        if token_end < Int32(0):
            token_end = Int32(0)
        if token_end > Int32(union_indices.shape[1]):
            token_end = Int32(union_indices.shape[1])
        num_kv = _page_major_num_tokens(kv_rows_u32)
        num_rows = Int32(q_u32.shape[0])
        num_heads = Int32(q_u32.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_multiq_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sTokenMask = storage.token_mask.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_head_pack * Int32(_MLA_Q_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
        p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _prefill_pipeline_stage_q_rows4_heads4_async(
            q_u32,
            q_base_addr,
            row_base,
            head_base,
            lane,
        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        token_base = Int32(0)
        while token_base < token_end:
            tile_end = cutlass.select_(
                token_base + Int32(_MLA_TOKEN_TILE) < token_end,
                token_base + Int32(_MLA_TOKEN_TILE),
                token_end,
            )
            if warp_head_pack == Int32(0):
                _prefill_stage_pair_union_tokens(
                    union_indices,
                    union_masks,
                    sTokenIdx,
                    sTokenMask,
                    row_group_idx_i,
                    token_base,
                    tile_end,
                    lane,
                )
            cute.arch.sync_threads()
            if warp_head_pack == Int32(0):
                _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
                for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
                    group_idx = Int32(block_offset)
                    _stage_kv_u32_block_async(
                        kv_rows_u32,
                        sTokenIdx,
                        Int32(_MLA_NOPE_U32_OFFSET)
                        + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                        Int32(_MLA_NOPE_GROUP_KV_VECS),
                        Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
                        kv_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
                        num_kv,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                _stage_kv_u32_block_async(
                    kv_rows_u32,
                    sTokenIdx,
                    Int32(_MLA_ROPE_U32_OFFSET),
                    Int32(_MLA_ROPE_VECS),
                    Int32(_MLA_ROPE_VECS),
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    num_kv,
                    lane,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            score_frag = cute.make_rmem_tensor(frag_layout, Float32)
            _prefill_qk_compute_rows4_heads4_from_staged_data(
                score_frag,
                q_base_addr,
                kv_base_addr,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                sScale,
                sTokenIdx,
                row_base,
                head_base,
                tile_end - token_base,
                Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
                num_rows,
                num_heads,
                num_kv,
                lane,
            )
            _prefill_rows4_mask_score_frag_by_token_mask(
                score_frag,
                sTokenMask,
                tile_end - token_base,
                lane,
            )
            _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
            _prefill_rescale_output_groups(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                o_frag_rope,
                o_rescale_frag,
            )
            p_frag = cute.make_rmem_tensor(p_layout, Uint32)
            _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
            _accumulate_pv_groups_from_p_frag_staged(
                o_frag0,
                o_frag1,
                o_frag2,
                o_frag3,
                o_frag4,
                o_frag5,
                o_frag6,
                p_frag,
                sScale,
                kv_base_addr,
                lane,
            )
            _literal_pv_mma_into_ofrag_bf16(
                o_frag_rope,
                p_frag,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                Int32(_MLA_ROPE_VECS),
                lane,
            )
            token_base = tile_end

        _prefill_rows4_heads4_store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            row_base,
            head_base,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _prefill_rows4_heads4_store_lse(lse_output, row_base, head_base, m_frag, d_frag, lane)


class SparseMLAPrefillRows4Heads16TwoTierUnionKernel:
    """Exact rows4-heads16 kernel over main and extra sparse-KV tiers."""

    def __init__(self, head_tiles: int):
        self.head_tiles = int(head_tiles)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        union_indices: cute.Tensor,
        union_masks: cute.Tensor,
        union_counts: cute.Tensor,
        extra_kv_rows_u32: cute.Tensor,
        extra_kv_scales: cute.Tensor,
        extra_union_indices: cute.Tensor,
        extra_union_masks: cute.Tensor,
        extra_union_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_rows_u32,
            kv_scales,
            union_indices,
            union_masks,
            union_counts,
            extra_kv_rows_u32,
            extra_kv_scales,
            extra_union_indices,
            extra_union_masks,
            extra_union_counts,
            output,
            lse_output,
        ).launch(
            grid=(_ceil_div(output.shape[0], _PREFILL_MULTI_Q4_ROWS), self.head_tiles, 1),
            block=[_MLA_WARP_THREADS, _PREFILL_MULTI_Q_HEADS, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_rows_u32: cute.Tensor,
        kv_scales: cute.Tensor,
        union_indices: cute.Tensor,
        union_masks: cute.Tensor,
        union_counts: cute.Tensor,
        extra_kv_rows_u32: cute.Tensor,
        extra_kv_scales: cute.Tensor,
        extra_union_indices: cute.Tensor,
        extra_union_masks: cute.Tensor,
        extra_union_counts: cute.Tensor,
        output: cute.Tensor,
        lse_output: cute.Tensor | None,
    ):
        lane, warp_head_pack, _ = cute.arch.thread_idx()
        lane = Int32(lane)
        warp_head_pack = Int32(warp_head_pack)
        row_group_idx, head_tile_idx, _ = cute.arch.block_idx()
        row_group_idx_i = Int32(row_group_idx)
        row_base = Int32(row_group_idx * _PREFILL_MULTI_Q4_ROWS)
        head_base = Int32(head_tile_idx * _PREFILL_MULTI_Q4_HEADS) + warp_head_pack * Int32(_PREFILL_MULTI_Q4_HEADS_PER_WARP)
        num_rows = Int32(q_u32.shape[0])
        num_heads = Int32(q_u32.shape[1])

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_prefill_multiq_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sTokenMask = storage.token_mask.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_stage_base = shared_ptr_to_u32(storage.q_stage.data_ptr())
        q_base_addr = q_stage_base + warp_head_pack * Int32(_MLA_Q_STAGE_BYTES)
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

        md_layout = cute.make_layout((1, 2), stride=(2, 1))
        o_layout = cute.make_layout(
            (1, _MLA_VO_NUM_MMA_D, 8),
            stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1),
        )

        m_frag = cute.make_rmem_tensor(md_layout, Float32)
        d_frag = cute.make_rmem_tensor(md_layout, Float32)
        o_rescale_frag = cute.make_rmem_tensor(md_layout, Float32)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(0.0)
            o_rescale_frag[0, row_slot] = Float32(1.0)

        o_frag0 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag1 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag2 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag3 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag4 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag5 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag6 = cute.make_rmem_tensor(o_layout, Float32)
        o_frag_rope = cute.make_rmem_tensor(o_layout, Float32)
        _prefill_zero_output_groups(
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _prefill_pipeline_stage_q_rows4_heads4_async(
            q_u32,
            q_base_addr,
            row_base,
            head_base,
            lane,
        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        _prefill_rows4_process_union_source(
            kv_rows_u32,
            kv_scales,
            union_indices,
            union_masks,
            union_counts,
            sTokenIdx,
            sTokenMask,
            sScale,
            row_group_idx_i,
            q_base_addr,
            kv_base_addr,
            row_base,
            head_base,
            warp_head_pack,
            num_rows,
            num_heads,
            lane,
            m_frag,
            d_frag,
            o_rescale_frag,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )
        _prefill_rows4_process_union_source(
            extra_kv_rows_u32,
            extra_kv_scales,
            extra_union_indices,
            extra_union_masks,
            extra_union_counts,
            sTokenIdx,
            sTokenMask,
            sScale,
            row_group_idx_i,
            q_base_addr,
            kv_base_addr,
            row_base,
            head_base,
            warp_head_pack,
            num_rows,
            num_heads,
            lane,
            m_frag,
            d_frag,
            o_rescale_frag,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
        )

        _prefill_rows4_heads4_store_output_groups(
            output,
            o_frag0,
            o_frag1,
            o_frag2,
            o_frag3,
            o_frag4,
            o_frag5,
            o_frag6,
            o_frag_rope,
            d_frag,
            row_base,
            head_base,
            lane,
        )
        if cutlass.const_expr(lse_output is not None):
            _prefill_rows4_heads4_store_lse(lse_output, row_base, head_base, m_frag, d_frag, lane)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_pair_kernel(head_tiles: int) -> SparseMLAPrefillPairReuseKernel:
    return SparseMLAPrefillPairReuseKernel(head_tiles)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_intersection_kernel(
    head_tiles: int,
) -> SparseMLAPrefillPairIntersectionKernel:
    return SparseMLAPrefillPairIntersectionKernel(head_tiles)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_union_kernel(head_tiles: int) -> SparseMLAPrefillPairUnionKernel:
    return SparseMLAPrefillPairUnionKernel(head_tiles)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_rows16_heads4_exact_kernel(
    head_groups: int,
) -> SparseMLAPrefillRows16Heads4ExactKernel:
    return SparseMLAPrefillRows16Heads4ExactKernel(head_groups)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_rows16_heads4_union_kernel(
    head_groups: int,
) -> SparseMLAPrefillRows16Heads4UnionKernel:
    return SparseMLAPrefillRows16Heads4UnionKernel(head_groups)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_rows16_heads4_common_kernel(
    head_groups: int,
) -> SparseMLAPrefillRows16Heads4CommonKernel:
    return SparseMLAPrefillRows16Heads4CommonKernel(head_groups)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel(
    head_groups: int,
) -> SparseMLAPrefillRows16Heads4CommonStreamQKernel:
    return SparseMLAPrefillRows16Heads4CommonStreamQKernel(head_groups)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_rows16_heads4_common_two_source_stream_q_kernel(
    head_groups: int,
) -> SparseMLAPrefillRows16Heads4CommonTwoSourceStreamQKernel:
    return SparseMLAPrefillRows16Heads4CommonTwoSourceStreamQKernel(head_groups)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_rows4_heads16_union_kernel(
    head_tiles: int,
) -> SparseMLAPrefillRows4Heads16UnionKernel:
    return SparseMLAPrefillRows4Heads16UnionKernel(head_tiles)


@lru_cache(maxsize=8)
def _build_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
    head_tiles: int,
) -> SparseMLAPrefillRows4Heads16TwoTierUnionKernel:
    return SparseMLAPrefillRows4Heads16TwoTierUnionKernel(head_tiles)


def clear_sparse_mla_prefill_kernel_cache() -> None:
    _build_sparse_mla_prefill_pair_kernel.cache_clear()
    _build_sparse_mla_prefill_intersection_kernel.cache_clear()
    _build_sparse_mla_prefill_union_kernel.cache_clear()
    _build_sparse_mla_prefill_rows16_heads4_exact_kernel.cache_clear()
    _build_sparse_mla_prefill_rows16_heads4_union_kernel.cache_clear()
    _build_sparse_mla_prefill_rows16_heads4_common_kernel.cache_clear()
    _build_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel.cache_clear()
    _build_sparse_mla_prefill_rows16_heads4_common_two_source_stream_q_kernel.cache_clear()
    _build_sparse_mla_prefill_rows4_heads16_union_kernel.cache_clear()
    _build_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel.cache_clear()


def supports_sparse_mla_prefill_pair_reuse_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    v_head_dim: int,
) -> bool:
    if os.environ.get("B12X_MLA_DSV4_PREFILL_ENABLE_KERNEL", "0") != "1":
        return False
    if q_all.ndim != 3 or page_table_1.ndim != 2:
        return False
    if q_all.shape[0] % _PREFILL_Q_TILE != 0:
        return False
    if q_all.shape[1:] != (_PREFILL_HEADS, _MLA_HEAD_DIM):
        return False
    if page_table_1.shape != (q_all.shape[0], _PREFILL_TOPK):
        return False
    if int(v_head_dim) != _MLA_HEAD_DIM:
        return False
    if kv_cache.ndim == 4 and (
        kv_cache.shape[1] <= 0 or kv_cache.shape[2:] != (1, _MLA_PACKED_DIM)
    ):
        return False
    if kv_cache.ndim == 2 and kv_cache.shape[1] % _MLA_PACKED_DIM != 0:
        return False
    if _PREFILL_SHARED_BYTES >= 99 * 1024:
        return False
    return (
        select_sparse_mla_traits(
            q_all=q_all,
            kv_cache=kv_cache,
            page_table_1=page_table_1,
            output_dtype=q_all.dtype,
            v_head_dim=v_head_dim,
        )
        is not None
    )


def supports_sparse_mla_prefill_rows16_heads4_exact_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    v_head_dim: int,
) -> bool:
    if os.environ.get("B12X_MLA_DSV4_PREFILL_MULTIQ_EXACT", "0") != "1":
        return False
    if q_all.ndim != 3 or page_table_1.ndim != 2:
        return False
    if q_all.shape[0] % _PREFILL_MULTI_Q_ROWS != 0:
        return False
    if q_all.shape[1:] != (_PREFILL_HEADS, _MLA_HEAD_DIM):
        return False
    if page_table_1.shape != (q_all.shape[0], _PREFILL_TOPK):
        return False
    if int(v_head_dim) != _MLA_HEAD_DIM:
        return False
    if kv_cache.ndim == 4 and (
        kv_cache.shape[1] <= 0 or kv_cache.shape[2:] != (1, _MLA_PACKED_DIM)
    ):
        return False
    if kv_cache.ndim == 2 and kv_cache.shape[1] % _MLA_PACKED_DIM != 0:
        return False
    if _PREFILL_MULTI_Q_SHARED_BYTES >= 99 * 1024:
        return False
    return (
        select_sparse_mla_traits(
            q_all=q_all,
            kv_cache=kv_cache,
            page_table_1=page_table_1,
            output_dtype=q_all.dtype,
            v_head_dim=v_head_dim,
        )
        is not None
    )


def supports_sparse_mla_prefill_rows16_heads4_union_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    union_indices: torch.Tensor,
    union_masks: torch.Tensor,
    union_counts: torch.Tensor,
    v_head_dim: int,
) -> bool:
    if os.environ.get("B12X_MLA_DSV4_PREFILL_MULTIQ_UNION", "0") != "1":
        return False
    if q_all.ndim != 3 or q_all.shape[0] % _PREFILL_MULTI_Q_ROWS != 0:
        return False
    if q_all.shape[1:] != (_PREFILL_HEADS, _MLA_HEAD_DIM):
        return False
    group_count = q_all.shape[0] // _PREFILL_MULTI_Q_ROWS
    if union_indices.dtype != torch.int32 or union_masks.dtype != torch.int32:
        return False
    if union_indices.ndim != 2 or union_masks.shape != union_indices.shape:
        return False
    if union_indices.shape[0] != group_count:
        return False
    if union_counts.dtype != torch.int32 or union_counts.shape != (group_count,):
        return False
    if union_indices.device != q_all.device or union_masks.device != q_all.device:
        return False
    if union_counts.device != q_all.device:
        return False
    if int(v_head_dim) != _MLA_HEAD_DIM:
        return False
    if kv_cache.ndim == 4 and (
        kv_cache.shape[1] <= 0 or kv_cache.shape[2:] != (1, _MLA_PACKED_DIM)
    ):
        return False
    if kv_cache.ndim == 2 and kv_cache.shape[1] % _MLA_PACKED_DIM != 0:
        return False
    if _PREFILL_MULTI_Q_SHARED_BYTES >= 99 * 1024:
        return False
    if q_all.device.type != "cuda" or kv_cache.device.type != "cuda":
        return False
    if q_all.dtype != torch.bfloat16:
        return False
    if kv_cache.dtype not in (torch.uint8, torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        return False
    return True


def supports_sparse_mla_prefill_rows16_heads4_common_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    common_indices: torch.Tensor,
    common_counts: torch.Tensor,
    v_head_dim: int,
) -> bool:
    if os.environ.get("B12X_MLA_DSV4_PREFILL_MULTIQ_COMMON", "0") != "1":
        return False
    if q_all.ndim != 3 or q_all.shape[0] % _PREFILL_MULTI_Q_ROWS != 0:
        return False
    if q_all.shape[1:] != (_PREFILL_HEADS, _MLA_HEAD_DIM):
        return False
    group_count = q_all.shape[0] // _PREFILL_MULTI_Q_ROWS
    if common_indices.dtype != torch.int32 or common_indices.ndim != 2:
        return False
    if common_indices.shape[0] != group_count:
        return False
    if common_indices.shape[1] <= 0 or common_indices.shape[1] > 512:
        return False
    if common_counts.dtype != torch.int32 or common_counts.shape != (group_count,):
        return False
    if common_indices.device != q_all.device or common_counts.device != q_all.device:
        return False
    if int(v_head_dim) != _MLA_HEAD_DIM:
        return False
    if kv_cache.ndim == 4 and (
        kv_cache.shape[1] <= 0 or kv_cache.shape[2:] != (1, _MLA_PACKED_DIM)
    ):
        return False
    if kv_cache.ndim == 2 and kv_cache.shape[1] % _MLA_PACKED_DIM != 0:
        return False
    if _PREFILL_MULTI_Q_SHARED_BYTES >= 99 * 1024:
        return False
    if q_all.device.type != "cuda" or kv_cache.device.type != "cuda":
        return False
    if q_all.dtype != torch.bfloat16:
        return False
    if kv_cache.dtype not in (torch.uint8, torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        return False
    return True


def supports_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    common_indices: torch.Tensor,
    common_counts: torch.Tensor,
    v_head_dim: int,
) -> bool:
    if os.environ.get("B12X_MLA_DSV4_PREFILL_MULTIQ_STREAMQ", "0") != "1":
        return False
    if _PREFILL_MULTI_Q_STREAM_SHARED_BYTES >= 99 * 1024:
        return False
    return supports_sparse_mla_prefill_rows16_heads4_common_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        common_indices=common_indices,
        common_counts=common_counts,
        v_head_dim=v_head_dim,
    )


def supports_sparse_mla_prefill_rows16_heads4_common_two_source_stream_q_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    common_indices: torch.Tensor,
    common_counts: torch.Tensor,
    extra_kv_cache: torch.Tensor,
    extra_common_indices: torch.Tensor,
    extra_common_counts: torch.Tensor,
    v_head_dim: int,
) -> bool:
    if os.environ.get("B12X_MLA_DSV4_PREFILL_MULTIQ_STREAMQ", "0") != "1":
        return False
    return supports_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        common_indices=common_indices,
        common_counts=common_counts,
        v_head_dim=v_head_dim,
    ) and supports_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel(
        q_all=q_all,
        kv_cache=extra_kv_cache,
        common_indices=extra_common_indices,
        common_counts=extra_common_counts,
        v_head_dim=v_head_dim,
    )


def supports_sparse_mla_prefill_rows4_heads16_union_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    union_indices: torch.Tensor,
    union_masks: torch.Tensor,
    union_counts: torch.Tensor,
    v_head_dim: int,
) -> bool:
    if os.environ.get("B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION", "0") != "1":
        return False
    if q_all.ndim != 3 or q_all.shape[0] <= 0:
        return False
    if q_all.shape[2] != _MLA_HEAD_DIM:
        return False
    q_heads = int(q_all.shape[1])
    if (
        q_heads <= 0
        or q_heads > _PREFILL_HEADS
        or q_heads % _PREFILL_MULTI_Q4_HEADS != 0
    ):
        return False
    if union_indices.dtype != torch.int32 or union_masks.dtype != torch.int32:
        return False
    if union_indices.ndim != 2 or union_masks.shape != union_indices.shape:
        return False
    if union_counts.dtype != torch.int32 or union_counts.ndim != 1:
        return False
    group_count = int(union_counts.shape[0])
    if group_count != _ceil_div(int(q_all.shape[0]), _PREFILL_MULTI_Q4_ROWS):
        return False
    if union_indices.shape[0] != group_count:
        return False
    if union_indices.device != q_all.device or union_masks.device != q_all.device:
        return False
    if union_counts.device != q_all.device:
        return False
    if int(v_head_dim) != _MLA_HEAD_DIM:
        return False
    if kv_cache.ndim == 4 and (
        kv_cache.shape[1] <= 0 or kv_cache.shape[2:] != (1, _MLA_PACKED_DIM)
    ):
        return False
    if kv_cache.ndim == 2 and kv_cache.shape[1] % _MLA_PACKED_DIM != 0:
        return False
    if _PREFILL_MULTI_Q_SHARED_BYTES >= 99 * 1024:
        return False
    if q_all.device.type != "cuda" or kv_cache.device.type != "cuda":
        return False
    if q_all.dtype != torch.bfloat16:
        return False
    if kv_cache.dtype not in (torch.uint8, torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        return False
    return True


def supports_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    union_indices: torch.Tensor,
    union_masks: torch.Tensor,
    union_counts: torch.Tensor,
    extra_kv_cache: torch.Tensor,
    extra_union_indices: torch.Tensor,
    extra_union_masks: torch.Tensor,
    extra_union_counts: torch.Tensor,
    v_head_dim: int,
) -> bool:
    return supports_sparse_mla_prefill_rows4_heads16_union_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        union_indices=union_indices,
        union_masks=union_masks,
        union_counts=union_counts,
        v_head_dim=v_head_dim,
    ) and supports_sparse_mla_prefill_rows4_heads16_union_kernel(
        q_all=q_all,
        kv_cache=extra_kv_cache,
        union_indices=extra_union_indices,
        union_masks=extra_union_masks,
        union_counts=extra_union_counts,
        v_head_dim=v_head_dim,
    )


def build_sparse_mla_prefill_pair_intersection_tables(
    *,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build compact common/residual token lists for adjacent-row prefill pairs.

    This correctness-first builder allocates temporary tensors and is not
    CUDA-graph safe. Production serving should either precompute equivalent
    metadata before graph capture or replace it with a graph-safe producer
    kernel.
    """

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "building DSv4 prefill intersection tables allocates and is not "
            "safe during CUDA graph capture"
        )
    if page_table_1.dtype != torch.int32 or page_table_1.ndim != 2:
        raise ValueError("page_table_1 must be int32[rows,width]")
    rows, width = map(int, page_table_1.shape)
    if rows % _PREFILL_Q_TILE != 0:
        raise ValueError("page_table_1 rows must be even for adjacent-row pairs")
    if width <= 0 or width > 512:
        raise ValueError(f"page_table_1 width must be in [1, 512], got {width}")
    if active_token_counts.dtype != torch.int32 or active_token_counts.shape != (rows,):
        raise ValueError("active_token_counts must be int32[rows]")
    if active_token_counts.device != page_table_1.device:
        raise ValueError("active_token_counts must be on the same device as page_table_1")

    pair_count = rows // _PREFILL_Q_TILE
    row0 = page_table_1[0::2].contiguous()
    row1 = page_table_1[1::2].contiguous()
    active0 = active_token_counts[0::2].clamp(min=0, max=width)
    active1 = active_token_counts[1::2].clamp(min=0, max=width)
    positions = torch.arange(width, dtype=torch.int32, device=page_table_1.device)
    valid0 = (positions.unsqueeze(0) < active0.unsqueeze(1)) & (row0 >= 0)
    valid1 = (positions.unsqueeze(0) < active1.unsqueeze(1)) & (row1 >= 0)

    eq01 = row0.unsqueeze(2) == row1.unsqueeze(1)
    in1 = (eq01 & valid1.unsqueeze(1)).any(dim=2)
    in0 = (eq01 & valid0.unsqueeze(2)).any(dim=1)
    common0_mask = valid0 & in1
    residual0_mask = valid0 & ~in1
    residual1_mask = valid1 & ~in0

    def _compact(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        order_key = torch.where(mask, positions.unsqueeze(0), positions.unsqueeze(0) + width)
        order = torch.argsort(order_key, dim=1)
        compact_values = torch.gather(values, 1, order)
        compact_mask = torch.gather(mask, 1, order)
        out = torch.full((pair_count, width), -1, dtype=torch.int32, device=values.device)
        out.copy_(torch.where(compact_mask, compact_values, out))
        counts = mask.sum(dim=1, dtype=torch.int32)
        return out.contiguous(), counts.contiguous()

    common_indices, common_counts = _compact(row0, common0_mask)
    residual0_indices, residual0_counts = _compact(row0, residual0_mask)
    residual1_indices, residual1_counts = _compact(row1, residual1_mask)
    return (
        common_indices,
        common_counts,
        residual0_indices,
        residual0_counts,
        residual1_indices,
        residual1_counts,
    )


def build_sparse_mla_prefill_pair_union_tables(
    *,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one compact token-union list plus per-token row mask per pair."""

    (
        common_indices,
        common_counts,
        residual0_indices,
        residual0_counts,
        residual1_indices,
        residual1_counts,
    ) = build_sparse_mla_prefill_pair_intersection_tables(
        page_table_1=page_table_1,
        active_token_counts=active_token_counts,
    )
    pair_count = int(common_indices.shape[0])
    width = int(common_indices.shape[1])
    union_width = width * 2
    positions = torch.arange(union_width, dtype=torch.int32, device=page_table_1.device)
    union_counts = common_counts + residual0_counts + residual1_counts

    common_pos = positions.unsqueeze(0).expand(pair_count, -1)
    residual0_pos = common_pos - common_counts.unsqueeze(1)
    residual1_pos = residual0_pos - residual0_counts.unsqueeze(1)
    common_valid = common_pos < common_counts.unsqueeze(1)
    residual0_valid = (
        common_pos >= common_counts.unsqueeze(1)
    ) & (common_pos < (common_counts + residual0_counts).unsqueeze(1))
    residual1_valid = (
        common_pos >= (common_counts + residual0_counts).unsqueeze(1)
    ) & (common_pos < union_counts.unsqueeze(1))

    common_gather = common_pos.clamp(min=0, max=width - 1).to(torch.long)
    residual0_gather = residual0_pos.clamp(min=0, max=width - 1).to(torch.long)
    residual1_gather = residual1_pos.clamp(min=0, max=width - 1).to(torch.long)
    common_values = torch.gather(common_indices, 1, common_gather)
    residual0_values = torch.gather(residual0_indices, 1, residual0_gather)
    residual1_values = torch.gather(residual1_indices, 1, residual1_gather)

    union_indices = torch.full(
        (pair_count, union_width),
        -1,
        dtype=torch.int32,
        device=page_table_1.device,
    )
    union_masks = torch.zeros(
        (pair_count, union_width),
        dtype=torch.int32,
        device=page_table_1.device,
    )
    union_indices = torch.where(common_valid, common_values, union_indices)
    union_indices = torch.where(residual0_valid, residual0_values, union_indices)
    union_indices = torch.where(residual1_valid, residual1_values, union_indices)
    union_masks = torch.where(common_valid, torch.full_like(union_masks, 3), union_masks)
    union_masks = torch.where(residual0_valid, torch.full_like(union_masks, 1), union_masks)
    union_masks = torch.where(residual1_valid, torch.full_like(union_masks, 2), union_masks)
    return union_indices.contiguous(), union_masks.contiguous(), union_counts.contiguous()


def build_sparse_mla_prefill_rows16_union_tables(
    *,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a token-union table plus 16-bit row masks for rows16 CTAs.

    This is a prototype metadata builder: it allocates temporary tensors and is
    not CUDA-graph safe.  The measured kernel time excludes this builder; a
    production path needs graph-safe metadata production or planner-owned
    precomputed rows16 union tables.
    """

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "building DSv4 rows16 prefill union tables allocates and is not "
            "safe during CUDA graph capture"
        )
    if page_table_1.dtype != torch.int32 or page_table_1.ndim != 2:
        raise ValueError("page_table_1 must be int32[rows,width]")
    rows, width = map(int, page_table_1.shape)
    if rows % _PREFILL_MULTI_Q_ROWS != 0:
        raise ValueError("page_table_1 rows must be a multiple of 16 for rows16 union")
    if width <= 0 or width > 512:
        raise ValueError(f"page_table_1 width must be in [1, 512], got {width}")
    if active_token_counts.dtype != torch.int32 or active_token_counts.shape != (rows,):
        raise ValueError("active_token_counts must be int32[rows]")
    if active_token_counts.device != page_table_1.device:
        raise ValueError("active_token_counts must be on the same device as page_table_1")

    group_count = rows // _PREFILL_MULTI_Q_ROWS
    union_width = width * _PREFILL_MULTI_Q_ROWS
    union_indices = torch.full(
        (group_count, union_width),
        -1,
        dtype=torch.int32,
        device=page_table_1.device,
    )
    union_masks = torch.zeros(
        (group_count, union_width),
        dtype=torch.int32,
        device=page_table_1.device,
    )
    union_counts = torch.zeros((group_count,), dtype=torch.int32, device=page_table_1.device)

    positions = torch.arange(width, dtype=torch.int32, device=page_table_1.device)
    row_bits = (torch.ones((_PREFILL_MULTI_Q_ROWS,), dtype=torch.int32, device=page_table_1.device)
                << torch.arange(_PREFILL_MULTI_Q_ROWS, dtype=torch.int32, device=page_table_1.device))
    for group_idx in range(group_count):
        row_start = group_idx * _PREFILL_MULTI_Q_ROWS
        rows_i = page_table_1[row_start : row_start + _PREFILL_MULTI_Q_ROWS]
        active_i = active_token_counts[row_start : row_start + _PREFILL_MULTI_Q_ROWS].clamp(
            min=0,
            max=width,
        )
        valid_i = (positions.unsqueeze(0) < active_i.unsqueeze(1)) & (rows_i >= 0)
        flat_tokens = torch.where(valid_i, rows_i, torch.full_like(rows_i, -1)).reshape(-1)
        flat_tokens = flat_tokens[flat_tokens >= 0]
        if int(flat_tokens.numel()) == 0:
            continue
        unique_tokens = torch.unique(flat_tokens, sorted=True)
        count = min(int(unique_tokens.numel()), union_width)
        unique_tokens = unique_tokens[:count]

        present = ((rows_i.unsqueeze(2) == unique_tokens.view(1, 1, -1)) & valid_i.unsqueeze(2)).any(dim=1)
        masks = (present.to(torch.int32) * row_bits.view(-1, 1)).sum(dim=0, dtype=torch.int32)
        union_indices[group_idx, :count] = unique_tokens.to(torch.int32)
        union_masks[group_idx, :count] = masks
        union_counts[group_idx] = count

    return union_indices.contiguous(), union_masks.contiguous(), union_counts.contiguous()


def build_sparse_mla_prefill_rows4_union_tables(
    *,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a token-union table plus 4-bit row masks for rows4-heads16 CTAs."""

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "building DSv4 rows4 prefill union tables allocates and is not "
            "safe during CUDA graph capture"
        )
    if page_table_1.dtype != torch.int32 or page_table_1.ndim != 2:
        raise ValueError("page_table_1 must be int32[rows,width]")
    rows, width = map(int, page_table_1.shape)
    if rows % _PREFILL_MULTI_Q4_ROWS != 0:
        raise ValueError("page_table_1 rows must be a multiple of 4 for rows4 union")
    if width <= 0 or width > 512:
        raise ValueError(f"page_table_1 width must be in [1, 512], got {width}")
    if active_token_counts.dtype != torch.int32 or active_token_counts.shape != (rows,):
        raise ValueError("active_token_counts must be int32[rows]")
    if active_token_counts.device != page_table_1.device:
        raise ValueError("active_token_counts must be on the same device as page_table_1")

    group_count = rows // _PREFILL_MULTI_Q4_ROWS
    union_width = width * _PREFILL_MULTI_Q4_ROWS
    union_indices = torch.full(
        (group_count, union_width),
        -1,
        dtype=torch.int32,
        device=page_table_1.device,
    )
    union_masks = torch.zeros(
        (group_count, union_width),
        dtype=torch.int32,
        device=page_table_1.device,
    )
    union_counts = torch.zeros((group_count,), dtype=torch.int32, device=page_table_1.device)

    positions = torch.arange(width, dtype=torch.int32, device=page_table_1.device)
    row_bits = (torch.ones((_PREFILL_MULTI_Q4_ROWS,), dtype=torch.int32, device=page_table_1.device)
                << torch.arange(_PREFILL_MULTI_Q4_ROWS, dtype=torch.int32, device=page_table_1.device))
    for group_idx in range(group_count):
        row_start = group_idx * _PREFILL_MULTI_Q4_ROWS
        rows_i = page_table_1[row_start : row_start + _PREFILL_MULTI_Q4_ROWS]
        active_i = active_token_counts[row_start : row_start + _PREFILL_MULTI_Q4_ROWS].clamp(
            min=0,
            max=width,
        )
        valid_i = (positions.unsqueeze(0) < active_i.unsqueeze(1)) & (rows_i >= 0)
        flat_tokens = torch.where(valid_i, rows_i, torch.full_like(rows_i, -1)).reshape(-1)
        flat_tokens = flat_tokens[flat_tokens >= 0]
        if int(flat_tokens.numel()) == 0:
            continue
        unique_tokens = torch.unique(flat_tokens, sorted=True)
        count = min(int(unique_tokens.numel()), union_width)
        unique_tokens = unique_tokens[:count]

        present = ((rows_i.unsqueeze(2) == unique_tokens.view(1, 1, -1)) & valid_i.unsqueeze(2)).any(dim=1)
        masks = (present.to(torch.int32) * row_bits.view(-1, 1)).sum(dim=0, dtype=torch.int32)
        union_indices[group_idx, :count] = unique_tokens.to(torch.int32)
        union_masks[group_idx, :count] = masks
        union_counts[group_idx] = count

    return union_indices.contiguous(), union_masks.contiguous(), union_counts.contiguous()


def run_sparse_mla_prefill_pair_reuse_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run the adjacent-pair prefill prototype.

    Correctness requires each even row and following odd row to have identical
    sparse indices and active token count.  This function does not synchronize
    to validate that value-level precondition.
    """

    if not supports_sparse_mla_prefill_pair_reuse_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        v_head_dim=output.shape[-1],
    ):
        raise ValueError(
            "DSv4 prefill pair-reuse kernel supports only bf16[even_rows,64,512], "
            "page-major 256-token KV pages, and int32[rows,128] page tables"
        )
    if output.shape != (q_all.shape[0], q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(f"output must be bf16[rows,64,512], got {tuple(output.shape)}")
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    if active_token_counts.dtype != torch.int32 or active_token_counts.shape != (q_all.shape[0],):
        raise ValueError("active_token_counts must be int32[rows]")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill pair-reuse kernel is specialized for the default "
            f"512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (q_all.shape[0], q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError("lse_output must be float32[rows,64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    head_tiles = _ceil_div(int(output.shape[1]), _MLA_HEADS_PER_TILE)
    kernel = _build_sparse_mla_prefill_pair_kernel(head_tiles)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(page_table_1, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(active_token_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(page_table_1),
        _tensor_meta_key(active_token_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_tiles,
        "pair_reuse_q2",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_sparse_mla_prefill_rows16_heads4_exact_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run the exact 16-row x 4-head multi-Q prototype.

    Correctness requires every 16-row group to share identical sparse indices
    and active token counts. This function intentionally does not validate that
    value-level precondition so focused benchmarks can avoid extra allocations.
    """

    if not supports_sparse_mla_prefill_rows16_heads4_exact_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        v_head_dim=output.shape[-1],
    ):
        raise ValueError(
            "DSv4 prefill rows16-heads4 kernel supports only bf16[16n,64,512], "
            "page-major 256-token KV pages, int32[rows,128] page tables, and "
            "B12X_MLA_DSV4_PREFILL_MULTIQ_EXACT=1"
        )
    if output.shape != (q_all.shape[0], q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(f"output must be bf16[rows,64,512], got {tuple(output.shape)}")
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    if active_token_counts.dtype != torch.int32 or active_token_counts.shape != (q_all.shape[0],):
        raise ValueError("active_token_counts must be int32[rows]")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill rows16-heads4 kernel is specialized for the default "
            f"512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (q_all.shape[0], q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError("lse_output must be float32[rows,64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    head_groups = _ceil_div(int(output.shape[1]), _PREFILL_MULTI_Q_HEADS)
    kernel = _build_sparse_mla_prefill_rows16_heads4_exact_kernel(head_groups)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(page_table_1, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(active_token_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(page_table_1),
        _tensor_meta_key(active_token_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_groups,
        "rows16_heads4_exact",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_sparse_mla_prefill_rows16_heads4_union_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    union_indices: torch.Tensor,
    union_masks: torch.Tensor,
    union_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run the exact 16-row x 4-head multi-Q union-mask prototype."""

    if not supports_sparse_mla_prefill_rows16_heads4_union_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        union_indices=union_indices,
        union_masks=union_masks,
        union_counts=union_counts,
        v_head_dim=output.shape[-1],
    ):
        raise ValueError(
            "DSv4 prefill rows16-heads4 union kernel supports only bf16[16n,64,512], "
            "page-major 256-token KV pages, int32[group,union_width] union tables, "
            "and B12X_MLA_DSV4_PREFILL_MULTIQ_UNION=1"
        )
    if output.shape != (q_all.shape[0], q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(f"output must be bf16[rows,64,512], got {tuple(output.shape)}")
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill rows16-heads4 union kernel is specialized for the default "
            f"512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (q_all.shape[0], q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError("lse_output must be float32[rows,64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    head_groups = _ceil_div(int(output.shape[1]), _PREFILL_MULTI_Q_HEADS)
    kernel = _build_sparse_mla_prefill_rows16_heads4_union_kernel(head_groups)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(union_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(union_masks, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(union_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(union_indices),
        _tensor_meta_key(union_masks),
        _tensor_meta_key(union_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_groups,
        "rows16_heads4_union",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_sparse_mla_prefill_rows16_heads4_common_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    common_indices: torch.Tensor,
    common_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run the rows16 x heads4 common-token sparse prefill kernel."""

    if not supports_sparse_mla_prefill_rows16_heads4_common_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        common_indices=common_indices,
        common_counts=common_counts,
        v_head_dim=output.shape[-1],
    ):
        raise ValueError(
            "DSv4 prefill rows16-heads4 common kernel supports only "
            "bf16[16n,64,512], page-major KV pages, int32[group,width<=512] "
            "common tables, and B12X_MLA_DSV4_PREFILL_MULTIQ_COMMON=1"
        )
    if output.shape != (q_all.shape[0], q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(f"output must be bf16[rows,64,512], got {tuple(output.shape)}")
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill rows16-heads4 common kernel is specialized for the default "
            f"512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (q_all.shape[0], q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError("lse_output must be float32[rows,64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    head_groups = _ceil_div(int(output.shape[1]), _PREFILL_MULTI_Q_HEADS)
    kernel = _build_sparse_mla_prefill_rows16_heads4_common_kernel(head_groups)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(common_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(common_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(common_indices),
        _tensor_meta_key(common_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_groups,
        "rows16_heads4_common",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    common_indices: torch.Tensor,
    common_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run the low-shared-memory rows16 x heads4 common-token kernel."""

    if not supports_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        common_indices=common_indices,
        common_counts=common_counts,
        v_head_dim=output.shape[-1],
    ):
        raise ValueError(
            "DSv4 prefill rows16-heads4 stream-Q common kernel supports only "
            "bf16[16n,64,512], page-major KV pages, int32[group,width<=512] "
            "common tables, and B12X_MLA_DSV4_PREFILL_MULTIQ_STREAMQ=1"
        )
    if output.shape != (q_all.shape[0], q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(f"output must be bf16[rows,64,512], got {tuple(output.shape)}")
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill rows16-heads4 stream-Q common kernel is specialized for the default "
            f"512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (q_all.shape[0], q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError("lse_output must be float32[rows,64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    head_groups = _ceil_div(int(output.shape[1]), _PREFILL_MULTI_Q_HEADS)
    kernel = _build_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel(head_groups)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(common_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(common_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(common_indices),
        _tensor_meta_key(common_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_groups,
        "rows16_heads4_common_stream_q",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_sparse_mla_prefill_rows16_heads4_common_two_source_stream_q_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    common_indices: torch.Tensor,
    common_counts: torch.Tensor,
    extra_kv_cache: torch.Tensor,
    extra_common_indices: torch.Tensor,
    extra_common_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run one rows16 x heads4 stream-Q common-token kernel over two KV caches."""

    if not supports_sparse_mla_prefill_rows16_heads4_common_two_source_stream_q_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        common_indices=common_indices,
        common_counts=common_counts,
        extra_kv_cache=extra_kv_cache,
        extra_common_indices=extra_common_indices,
        extra_common_counts=extra_common_counts,
        v_head_dim=output.shape[-1],
    ):
        raise ValueError(
            "DSv4 prefill rows16-heads4 two-source stream-Q common kernel supports "
            "bf16[16n,64,512], page-major KV pages, int32[group,width<=512] "
            "common tables for both sources, and B12X_MLA_DSV4_PREFILL_MULTIQ_STREAMQ=1"
        )
    if output.shape != (q_all.shape[0], q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(f"output must be bf16[rows,64,512], got {tuple(output.shape)}")
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill rows16-heads4 two-source stream-Q common kernel is specialized "
            f"for the default 512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (q_all.shape[0], q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError("lse_output must be float32[rows,64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    extra_kv_pages_u32 = _extract_packed_kv_runtime_views(extra_kv_cache)
    head_groups = _ceil_div(int(output.shape[1]), _PREFILL_MULTI_Q_HEADS)
    kernel = _build_sparse_mla_prefill_rows16_heads4_common_two_source_stream_q_kernel(head_groups)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(common_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(common_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(extra_kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(extra_kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(extra_common_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(extra_common_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(common_indices),
        _tensor_meta_key(common_counts),
        _tensor_meta_key(extra_kv_pages_u32),
        _tensor_meta_key(extra_common_indices),
        _tensor_meta_key(extra_common_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_groups,
        "rows16_heads4_common_two_source_stream_q",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_sparse_mla_prefill_rows4_heads16_union_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    union_indices: torch.Tensor,
    union_masks: torch.Tensor,
    union_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run the exact 4-row x 16-head multi-Q union-mask prototype."""

    if not supports_sparse_mla_prefill_rows4_heads16_union_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        union_indices=union_indices,
        union_masks=union_masks,
        union_counts=union_counts,
        v_head_dim=output.shape[-1],
    ):
        raise ValueError(
            "DSv4 prefill rows4-heads16 union kernel supports only "
            "bf16[rows,heads,512] with heads a multiple of 16 up to 64, "
            "with rows covered by padded rows4 union tables, page-major 256-token "
            "KV pages, and B12X_MLA_DSV4_PREFILL_MULTIQ4_UNION=1"
        )
    output_rows = int(union_counts.shape[0]) * _PREFILL_MULTI_Q4_ROWS
    if output.shape != (output_rows, q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(
            f"output must be bf16[{output_rows},{q_all.shape[1]},512], "
            f"got {tuple(output.shape)}"
        )
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill rows4-heads16 union kernel is specialized for the default "
            f"512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (output_rows, q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError(f"lse_output must be float32[{output_rows},64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    head_tiles = _ceil_div(int(output.shape[1]), _PREFILL_MULTI_Q4_HEADS)
    kernel = _build_sparse_mla_prefill_rows4_heads16_union_kernel(head_tiles)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(union_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(union_masks, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(union_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(union_indices),
        _tensor_meta_key(union_masks),
        _tensor_meta_key(union_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_tiles,
        "rows4_heads16_union",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    union_indices: torch.Tensor,
    union_masks: torch.Tensor,
    union_counts: torch.Tensor,
    extra_kv_cache: torch.Tensor,
    extra_union_indices: torch.Tensor,
    extra_union_masks: torch.Tensor,
    extra_union_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run exact rows4-heads16 sparse prefill over main and extra KV tiers."""

    if not supports_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(
        q_all=q_all,
        kv_cache=kv_cache,
        union_indices=union_indices,
        union_masks=union_masks,
        union_counts=union_counts,
        extra_kv_cache=extra_kv_cache,
        extra_union_indices=extra_union_indices,
        extra_union_masks=extra_union_masks,
        extra_union_counts=extra_union_counts,
        v_head_dim=output.shape[-1],
    ):
        raise ValueError(
            "DSv4 prefill rows4-heads16 two-tier union kernel supports only "
            "bf16[rows,heads,512] with heads a multiple of 16 up to 64, "
            "rows covered by padded rows4 union tables, page-major KV caches, "
            "and int32 union tables"
        )
    output_rows = int(union_counts.shape[0]) * _PREFILL_MULTI_Q4_ROWS
    if output.shape != (output_rows, q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(
            f"output must be bf16[{output_rows},{q_all.shape[1]},512], "
            f"got {tuple(output.shape)}"
        )
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill rows4-heads16 two-tier union kernel is specialized "
            f"for the default 512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (output_rows, q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError(f"lse_output must be float32[{output_rows},64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    extra_kv_pages_u32 = _extract_packed_kv_runtime_views(extra_kv_cache)
    head_tiles = _ceil_div(int(output.shape[1]), _PREFILL_MULTI_Q4_HEADS)
    kernel = _build_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel(head_tiles)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(union_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(union_masks, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(union_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(extra_kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(extra_kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(extra_union_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(extra_union_masks, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(extra_union_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(union_indices),
        _tensor_meta_key(union_masks),
        _tensor_meta_key(union_counts),
        _tensor_meta_key(extra_kv_pages_u32),
        _tensor_meta_key(extra_union_indices),
        _tensor_meta_key(extra_union_masks),
        _tensor_meta_key(extra_union_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_tiles,
        "rows4_heads16_two_tier_union",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_sparse_mla_prefill_pair_intersection_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    common_indices: torch.Tensor,
    common_counts: torch.Tensor,
    residual0_indices: torch.Tensor,
    residual0_counts: torch.Tensor,
    residual1_indices: torch.Tensor,
    residual1_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run the exact V2 adjacent-pair intersection/residual prefill kernel."""

    pair_count = int(q_all.shape[0]) // _PREFILL_Q_TILE if q_all.ndim == 3 else -1
    if q_all.ndim != 3 or q_all.shape[0] % _PREFILL_Q_TILE != 0:
        raise ValueError("q_all must be bf16[even_rows,64,512]")
    if q_all.dtype != torch.bfloat16 or not q_all.is_cuda:
        raise ValueError("q_all must be CUDA bf16")
    if (int(q_all.shape[1]), int(q_all.shape[2])) != (_PREFILL_HEADS, _MLA_HEAD_DIM):
        raise ValueError(f"q_all must have shape [rows,{_PREFILL_HEADS},{_MLA_HEAD_DIM}]")
    if output.shape != (q_all.shape[0], q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(f"output must be bf16[rows,64,512], got {tuple(output.shape)}")
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    for name, values, counts in (
        ("common", common_indices, common_counts),
        ("residual0", residual0_indices, residual0_counts),
        ("residual1", residual1_indices, residual1_counts),
    ):
        if values.dtype != torch.int32 or values.shape != (pair_count, _PREFILL_TOPK):
            raise ValueError(f"{name}_indices must be int32[{pair_count},{_PREFILL_TOPK}]")
        if counts.dtype != torch.int32 or counts.shape != (pair_count,):
            raise ValueError(f"{name}_counts must be int32[{pair_count}]")
        if values.device != q_all.device or counts.device != q_all.device:
            raise ValueError(f"{name} tables must be on the same CUDA device as q_all")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill intersection kernel is specialized for the default "
            f"512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (q_all.shape[0], q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError("lse_output must be float32[rows,64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    head_tiles = _ceil_div(int(output.shape[1]), _MLA_HEADS_PER_TILE)
    kernel = _build_sparse_mla_prefill_intersection_kernel(head_tiles)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(common_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(common_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(residual0_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(residual0_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(residual1_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(residual1_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(common_indices),
        _tensor_meta_key(common_counts),
        _tensor_meta_key(residual0_indices),
        _tensor_meta_key(residual0_counts),
        _tensor_meta_key(residual1_indices),
        _tensor_meta_key(residual1_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_tiles,
        "pair_intersection_q2",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_sparse_mla_prefill_pair_union_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    union_indices: torch.Tensor,
    union_masks: torch.Tensor,
    union_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
) -> None:
    """Run the exact V2 adjacent-pair union/masked prefill kernel."""

    pair_count = int(q_all.shape[0]) // _PREFILL_Q_TILE if q_all.ndim == 3 else -1
    if q_all.ndim != 3 or q_all.shape[0] % _PREFILL_Q_TILE != 0:
        raise ValueError("q_all must be bf16[even_rows,64,512]")
    if q_all.dtype != torch.bfloat16 or not q_all.is_cuda:
        raise ValueError("q_all must be CUDA bf16")
    if (int(q_all.shape[1]), int(q_all.shape[2])) != (_PREFILL_HEADS, _MLA_HEAD_DIM):
        raise ValueError(f"q_all must have shape [rows,{_PREFILL_HEADS},{_MLA_HEAD_DIM}]")
    if output.shape != (q_all.shape[0], q_all.shape[1], _MLA_HEAD_DIM):
        raise ValueError(f"output must be bf16[rows,64,512], got {tuple(output.shape)}")
    if output.dtype != torch.bfloat16 or output.device != q_all.device:
        raise ValueError("output must be bf16 on the same CUDA device as q_all")
    if union_indices.dtype != torch.int32 or union_indices.shape != (pair_count, _PREFILL_UNION_TOPK):
        raise ValueError(f"union_indices must be int32[{pair_count},{_PREFILL_UNION_TOPK}]")
    if union_masks.dtype != torch.int32 or union_masks.shape != (pair_count, _PREFILL_UNION_TOPK):
        raise ValueError(f"union_masks must be int32[{pair_count},{_PREFILL_UNION_TOPK}]")
    if union_counts.dtype != torch.int32 or union_counts.shape != (pair_count,):
        raise ValueError(f"union_counts must be int32[{pair_count}]")
    if (
        union_indices.device != q_all.device
        or union_masks.device != q_all.device
        or union_counts.device != q_all.device
    ):
        raise ValueError("union tables must be on the same CUDA device as q_all")
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 prefill kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "DSv4 prefill union kernel is specialized for the default "
            f"512-dim scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (q_all.shape[0], q_all.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError("lse_output must be float32[rows,64]")
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    head_tiles = _ceil_div(int(output.shape[1]), _MLA_HEADS_PER_TILE)
    kernel = _build_sparse_mla_prefill_union_kernel(head_tiles)
    lse_arg = (
        None
        if lse_output is None
        else _to_kernel_tensor(lse_output, cutlass.Float32, assumed_align=16)
    )
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(union_indices, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(union_masks, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(union_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        lse_arg,
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(union_indices),
        _tensor_meta_key(union_masks),
        _tensor_meta_key(union_counts),
        _tensor_meta_key(output),
        None if lse_output is None else _tensor_meta_key(lse_output),
        head_tiles,
        "pair_union_q2",
    )
    _run_cached_host_launcher(kernel, cache_key, args)


__all__ = [
    "build_sparse_mla_prefill_pair_intersection_tables",
    "build_sparse_mla_prefill_pair_union_tables",
    "build_sparse_mla_prefill_rows4_union_tables",
    "build_sparse_mla_prefill_rows16_union_tables",
    "clear_sparse_mla_prefill_kernel_cache",
    "run_sparse_mla_prefill_pair_intersection_kernel",
    "run_sparse_mla_prefill_pair_union_kernel",
    "run_sparse_mla_prefill_pair_reuse_kernel",
    "run_sparse_mla_prefill_rows16_heads4_common_kernel",
    "run_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel",
    "run_sparse_mla_prefill_rows16_heads4_common_two_source_stream_q_kernel",
    "run_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel",
    "run_sparse_mla_prefill_rows4_heads16_union_kernel",
    "run_sparse_mla_prefill_rows16_heads4_exact_kernel",
    "run_sparse_mla_prefill_rows16_heads4_union_kernel",
    "supports_sparse_mla_prefill_pair_reuse_kernel",
    "supports_sparse_mla_prefill_rows16_heads4_common_kernel",
    "supports_sparse_mla_prefill_rows16_heads4_common_stream_q_kernel",
    "supports_sparse_mla_prefill_rows16_heads4_common_two_source_stream_q_kernel",
    "supports_sparse_mla_prefill_rows4_heads16_two_tier_union_kernel",
    "supports_sparse_mla_prefill_rows4_heads16_union_kernel",
    "supports_sparse_mla_prefill_rows16_heads4_exact_kernel",
    "supports_sparse_mla_prefill_rows16_heads4_union_kernel",
]
