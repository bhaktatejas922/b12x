"""MXFP8/BF16 sparse MLA kernels for the exact DSv4 sparse decode packed-cache contract."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import os
import warnings

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.runtime import from_dlpack

from b12x.attention import utils as attention_utils
from b12x.cute.fp4 import (
    bf16_mma_m16n16k16_f32,
    bfloat2_habs2,
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
    bfloat2_mul,
    broadcast_f32_to_bfloat2,
    byte_perm,
    cvt_f32_to_ue8m0,
    cvt_bf16x2_to_e4m3x2,
    fp8x4_e4m3_to_bfloat2x2,
    frag_layout_swizzle_16b_to_8b,
    frag_layout_swizzle_16b_to_8b_trans,
    get_ptr_as_int64,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_left_half_b16,
    ldmatrix_m8n8x4_right_half_b16,
    ldmatrix_m8n8x4_trans_b16,
    ldmatrix_m8n8x4_trans_left_half_b16,
    ldmatrix_m8n8x4_trans_right_half_b16,
    mxfp8_mma_m16n8k32_f32_e4m3,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_shared_v4_u32,
    ue8m0_to_output_scale,
)
from b12x.runtime_control import raise_if_kernel_resolution_frozen
from b12x.cute.utils import current_cuda_stream

from .reference_dsv4 import _MLA_GROUP_SIZE, _MLA_NOPE_DIM, _MLA_PACKED_DIM, _MLA_ROPE_DIM
from .traits_dsv4 import SparseMLATraits, select_sparse_mla_traits


_MLA_HEAD_DIM = _MLA_NOPE_DIM + _MLA_ROPE_DIM
_MLA_SCALE_GROUPS = _MLA_NOPE_DIM // _MLA_GROUP_SIZE
_MLA_OUTPUT_DIM = _MLA_NOPE_DIM
_MLA_WARP_THREADS = 32
_MLA_OUTPUT_FRAGMENTS_PER_LANE = _MLA_OUTPUT_DIM // _MLA_WARP_THREADS
_MLA_HEADS_PER_TILE = 16
_MLA_TOKEN_TILE = 32
_MLA_NOPE_GROUP_ELEMS = _MLA_GROUP_SIZE
_MLA_NOPE_GROUP_Q_U32 = _MLA_NOPE_GROUP_ELEMS // 2
_MLA_NOPE_GROUP_KV_U32 = _MLA_NOPE_GROUP_ELEMS // 4
_MLA_NOPE_GROUP_Q_VECS = (_MLA_NOPE_GROUP_ELEMS * 2) // 16
_MLA_NOPE_GROUP_KV_VECS = _MLA_NOPE_GROUP_ELEMS // 16
_MLA_NOPE_GROUP_KV_BF16_VECS = (_MLA_NOPE_GROUP_ELEMS * 2) // 16
_MLA_NOPE_QK_NUM_MMA_D = _MLA_NOPE_GROUP_ELEMS // 16
_MLA_ROPE_Q_U32 = _MLA_ROPE_DIM // 2
_MLA_ROPE_VECS = (_MLA_ROPE_DIM * 2) // 16
_MLA_Q_NOPE_STAGE_BYTES = _MLA_HEADS_PER_TILE * _MLA_NOPE_GROUP_ELEMS * 2
_MLA_Q_ROPE_STAGE_BYTES = _MLA_HEADS_PER_TILE * _MLA_ROPE_DIM * 2
_MLA_KV_NOPE_STAGE_BYTES = _MLA_TOKEN_TILE * _MLA_NOPE_GROUP_ELEMS
_MLA_KV_NOPE_QK_STRIDE_128B = 8
_MLA_KV_NOPE_QK_GROUP_BYTES = _MLA_TOKEN_TILE * _MLA_KV_NOPE_QK_STRIDE_128B * 16
_MLA_KV_NOPE_QK_STAGE_BYTES = _MLA_SCALE_GROUPS * _MLA_KV_NOPE_QK_GROUP_BYTES
_MLA_KV_ROPE_STAGE_BYTES = _MLA_TOKEN_TILE * _MLA_ROPE_DIM * 2
_MLA_Q_STAGE_BYTES = _MLA_SCALE_GROUPS * _MLA_Q_NOPE_STAGE_BYTES + _MLA_Q_ROPE_STAGE_BYTES
_MLA_KV_STAGE_BYTES = _MLA_KV_NOPE_QK_STAGE_BYTES + _MLA_KV_ROPE_STAGE_BYTES
_MLA_SCALE_STAGE_ELEMS = _MLA_TOKEN_TILE * _MLA_SCALE_GROUPS
_MLA_SCALE_BYTES = 8
_MLA_NOPE_ROPE_BYTES = _MLA_NOPE_DIM + _MLA_ROPE_DIM * 2
_MLA_PAGE_TOKEN_U32 = _MLA_NOPE_ROPE_BYTES // 4
_MLA_PAGE_SCALE_SECTION_BYTES = _MLA_NOPE_ROPE_BYTES
_MLA_NOPE_U32_OFFSET = 0
_MLA_SCALE_U32_OFFSET = _MLA_NOPE_DIM // 4
_MLA_ROPE_U32_OFFSET = _MLA_NOPE_DIM // 4
_MLA_NUM_MMA_KV = 2
_MLA_QK_NUM_MMA_D = 4
_MLA_VO_NUM_MMA_D = _MLA_NOPE_GROUP_ELEMS // 16
_EAGER_HOST_LAUNCHER_CACHE_SIZE = max(
    32,
    int(os.environ.get("B12X_MLA_EAGER_HOST_LAUNCHER_CACHE_SIZE", "64")),
)
_ENV_ACTIVE_SENTINEL_ZERO = "B12X_MLA_DSV4_ACTIVE_SENTINEL_ZERO"
_ENV_EXTRA_BF16_N16_COST = "B12X_MLA_DEBUG_EXTRA_BF16_N16_QK"
_ENV_TRUE_VALUES = ("1", "true", "yes", "on")
_DSV4_DEFAULT_SM_SCALE = _MLA_HEAD_DIM ** -0.5
_DSV4_DEFAULT_SM_SCALE_LOG2 = _DSV4_DEFAULT_SM_SCALE * attention_utils.LOG2_E


def _active_sentinel_zero_enabled() -> bool:
    return os.environ.get(_ENV_ACTIVE_SENTINEL_ZERO, "0").strip().lower() in _ENV_TRUE_VALUES


def _active_sentinel_zero_policy_key() -> int:
    return 1 if _active_sentinel_zero_enabled() else 0


def _extra_bf16_n16_cost_policy_key() -> int:
    return 1 if os.environ.get(_ENV_EXTRA_BF16_N16_COST, "0").strip().lower() in _ENV_TRUE_VALUES else 0


def _torch_to_cutlass_dtype(dtype: torch.dtype) -> type[cutlass.Numeric]:
    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    if dtype == torch.float32:
        return cutlass.Float32
    if dtype == torch.int32:
        return cutlass.Int32
    if dtype == torch.uint8:
        return cutlass.Uint8
    if dtype == torch.uint32:
        return cutlass.Uint32
    raise TypeError(f"unsupported dtype {dtype}")


def _to_kernel_tensor(
    tensor: torch.Tensor,
    dtype: type[cutlass.Numeric],
    *,
    assumed_align: int = 16,
    mark_dynamic: bool = True,
) -> cutlass.cute.Tensor:
    cute_tensor = from_dlpack(tensor, assumed_align=assumed_align)
    cute_tensor.element_type = dtype
    leading_dim = next((idx for idx, stride in enumerate(tensor.stride()) if stride == 1), None)
    if mark_dynamic and leading_dim is not None and tensor.ndim >= 2:
        cute_tensor = cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)
    return cute_tensor


def _tensor_meta_key(
    tensor: torch.Tensor,
) -> tuple[tuple[int, ...], tuple[int, ...], str, tuple[str, int | None]]:
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.dtype),
        (tensor.device.type, tensor.device.index),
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


def _workspace_contract_kv_tensors(
    workspace: object | None,
    kv_cache: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if workspace is None:
        return None, None
    contract_selector = getattr(workspace, "contract_kv_tensors_for", None)
    if callable(contract_selector):
        return contract_selector(kv_cache)
    return (
        getattr(workspace, "_contract_kv_rows", None),
        getattr(workspace, "_contract_kv_scales", None),
    )


def _run_cached_host_launcher(
    kernel: object,
    cache_key: tuple[object, ...],
    args: tuple[object, ...],
) -> None:
    cache, compiled = _launcher_cache_lookup(kernel, cache_key)
    if compiled is None:
        raise_if_kernel_resolution_frozen(
            "eager host launcher compile",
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


@cute.jit
def _warp_allreduce_sum(value: Float32) -> Float32:
    for shift in cutlass.range_constexpr(5):
        value = Float32(value + cute.arch.shuffle_sync_bfly(value, offset=1 << shift))
    return value


@cute.jit
def _warp_allreduce_max(value: Float32) -> Float32:
    for shift in cutlass.range_constexpr(5):
        value = attention_utils.fmax(value, cute.arch.shuffle_sync_bfly(value, offset=1 << shift))
    return value


@dsl_user_op
def _cp_async_load_128b_pred(
    smem_addr: Int32,
    gmem_addr: Int64,
    predicate: Int32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            Int32(predicate).ir_value(loc=loc, ip=ip),
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        " .reg .pred p;\n"
        " setp.ne.b32 p, $0, 0;\n"
        " @p cp.async.cg.shared.global.L2::128B [$1], [$2], 16;\n"
        "}",
        "r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _exp2_approx_ftz_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _log2_approx_ftz_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _byte_extract_u32(word: Uint32, byte_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(word).ir_value(loc=loc, ip=ip), Int32(byte_lane).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 bit_lane; shl.b32 bit_lane, $2, 3; bfe.u32 $0, $1, bit_lane, 8; }",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ue8m0_to_scale_f32(ue8m0_val: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(ue8m0_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .s32 exp_i;
                .reg .f32 exp_f;
                sub.s32 exp_i, $1, 127;
                cvt.rn.f32.s32 exp_f, exp_i;
                ex2.approx.ftz.f32 $0, exp_f;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def _permuted_offset_128b(row_idx, vec_idx, stride_128b):
    return row_idx * stride_128b + (vec_idx ^ (row_idx % 8))


@cute.jit
def _smem_addr_from_b128_offset(base_addr: Int32, offset_128b):
    return base_addr + Int32(offset_128b * 16)


@cute.jit
def _advance_offset_by_row_128b(offset_128b, step_size, row_stride_128b):
    return offset_128b + step_size * row_stride_128b


@cute.jit
def _advance_offset_by_column_128b_2(offset_128b, step_idx):
    xor_term = Int32(0x2) + (Int32(0x4) if step_idx % 2 == 1 else Int32(0))
    extra = Int32(8) if step_idx % 4 == 3 else Int32(0)
    return (offset_128b ^ xor_term) + extra


@cute.jit
def _page_major_page_block(kv_pages_u32: cute.Tensor) -> Int32:
    page_stride_bytes = kv_pages_u32.shape[1] * 4
    # SGLang's live cache pads each page by one byte per token:
    # 256 * (584 useful + 1 pad) = 149760 physical bytes.  Unit tests and
    # offline references may still pass the compact 584-byte stride.
    if cutlass.const_expr(page_stride_bytes % (_MLA_PACKED_DIM + 1) == 0):
        return Int32(page_stride_bytes // (_MLA_PACKED_DIM + 1))
    return Int32(page_stride_bytes // _MLA_PACKED_DIM)


@cute.jit
def _page_major_num_tokens(kv_pages_u32: cute.Tensor) -> Int32:
    return Int32(kv_pages_u32.shape[0]) * _page_major_page_block(kv_pages_u32)


@cute.jit
def _page_major_token_u32_offset(token_idx: Int32, page_block: Int32, token_base_u32: Int32):
    page_idx = token_idx // page_block
    page_token = token_idx - page_idx * page_block
    return page_idx, page_token * Int32(_MLA_PAGE_TOKEN_U32) + token_base_u32


@cute.jit
def _page_major_load_scale(
    kv_pages_u32: cute.Tensor,
    token_idx: Int32,
    group_idx: Int32,
    page_block: Int32,
) -> Float32:
    page_idx = token_idx // page_block
    page_token = token_idx - page_idx * page_block
    scale_byte_offset = (
        page_block * Int32(_MLA_PAGE_SCALE_SECTION_BYTES)
        + page_token * Int32(_MLA_SCALE_BYTES)
        + group_idx
    )
    scale_u32_offset = scale_byte_offset // Int32(4)
    byte_lane = scale_byte_offset - scale_u32_offset * Int32(4)
    packed = Uint32(kv_pages_u32[page_idx, scale_u32_offset])
    return _ue8m0_to_scale_f32(_byte_extract_u32(packed, byte_lane))


@cute.jit
def _stage_token_indices(
    page_table_1: cute.Tensor,
    sTokenIdx: cute.Tensor,
    q_idx: Int32,
    token_base: Int32,
    token_end: Int32,
    lane: Int32,
):
    token_local = lane
    while token_local < Int32(_MLA_TOKEN_TILE):
        token_pos = token_base + token_local
        sTokenIdx[token_local] = (
            Int32(page_table_1[q_idx, token_pos]) if token_pos < token_end else Int32(-1)
        )
        token_local += Int32(_MLA_WARP_THREADS)


@cute.jit
def _stage_token_scales(
    kv_pages_u32: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    group_idx: Int32,
    num_kv: Int32,
    lane: Int32,
):
    page_block = _page_major_page_block(kv_pages_u32)
    token_local = lane
    while token_local < Int32(_MLA_TOKEN_TILE):
        token_idx = Int32(sTokenIdx[token_local])
        sScale[token_local] = (
            _page_major_load_scale(kv_pages_u32, token_idx, group_idx, page_block)
            if token_idx >= Int32(0) and token_idx < num_kv
            else Float32(0.0)
        )
        token_local += Int32(_MLA_WARP_THREADS)


@cute.jit
def _stage_all_token_scales(
    kv_pages_u32: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    num_kv: Int32,
    lane: Int32,
):
    page_block = _page_major_page_block(kv_pages_u32)
    linear = lane
    total = Int32(_MLA_SCALE_STAGE_ELEMS)
    while linear < total:
        group_idx = linear // Int32(_MLA_TOKEN_TILE)
        token_local = linear - group_idx * Int32(_MLA_TOKEN_TILE)
        token_idx = Int32(sTokenIdx[token_local])
        sScale[linear] = (
            _page_major_load_scale(kv_pages_u32, token_idx, group_idx, page_block)
            if token_idx >= Int32(0) and token_idx < num_kv
            else Float32(0.0)
        )
        linear += Int32(_MLA_WARP_THREADS)


@cute.jit
def _clamp_active_token_count(
    active_token_counts: cute.Tensor,
    q_idx: Int32,
    max_width: Int32,
) -> Int32:
    token_end = Int32(active_token_counts[q_idx])
    if token_end < Int32(0):
        token_end = Int32(0)
    if token_end > max_width:
        token_end = max_width
    return token_end


def _extract_packed_kv_runtime_views(
    kv_cache: torch.Tensor,
) -> torch.Tensor:
    if kv_cache.ndim == 4:
        if kv_cache.shape[2:] != (1, _MLA_PACKED_DIM):
            raise ValueError(f"DSv4 cosmetic kv_cache must be (pages, page_block, 1, 584), got {tuple(kv_cache.shape)}")
        page_block = int(kv_cache.shape[1])
        page_bytes = page_block * _MLA_PACKED_DIM
        kv_cache_bytes = kv_cache.view(torch.uint8)
        if kv_cache_bytes.is_contiguous():
            kv_pages_bytes = kv_cache_bytes.reshape(kv_cache.shape[0], page_bytes)
        else:
            # SGLang's live DSv4 cache is a cosmetic token-row view over a
            # page-major arena with padding between pages.  The main tier uses
            # shape=(pages, 256, 1, 584), stride=(149760, 584, 584, 1).  The
            # extra tier can use much smaller logical page blocks such as
            # shape=(pages, 2, 1, 584), stride=(1728, 584, 584, 1).  Expose a
            # raw page view preserving the physical page stride.  The kernel
            # derives the logical page_block from the shape and ignores bytes
            # beyond page_block * 584.  This must stay allocation-free because
            # the path runs during CUDA graph capture.
            if kv_cache_bytes.stride(-1) != 1:
                raise ValueError(
                    "DSv4 cosmetic kv_cache must have unit last stride to expose "
                    f"the page-major arena without allocation; got stride={tuple(kv_cache_bytes.stride())}"
                )
            if kv_cache_bytes.stride(1) != _MLA_PACKED_DIM:
                raise ValueError(
                    "DSv4 cosmetic kv_cache token stride must match packed width; "
                    f"got stride={tuple(kv_cache_bytes.stride())}, packed={_MLA_PACKED_DIM}"
                )
            if kv_cache_bytes.stride(0) < page_bytes:
                raise ValueError(
                    "DSv4 cosmetic kv_cache page stride is smaller than useful page bytes; "
                    f"stride0={kv_cache_bytes.stride(0)} page_bytes={page_bytes}"
                )
            if kv_cache_bytes.stride(0) % 4 != 0:
                raise ValueError(
                    "DSv4 cosmetic kv_cache page stride must be 4-byte aligned; "
                    f"got stride0={kv_cache_bytes.stride(0)}"
                )
            kv_pages_bytes = torch.as_strided(
                kv_cache_bytes,
                size=(kv_cache.shape[0], kv_cache_bytes.stride(0)),
                stride=(kv_cache_bytes.stride(0), 1),
                storage_offset=kv_cache_bytes.storage_offset(),
            )
    elif kv_cache.ndim == 2:
        if kv_cache.shape[1] % _MLA_PACKED_DIM != 0:
            raise ValueError(f"DSv4 raw page width must be divisible by {_MLA_PACKED_DIM}, got {kv_cache.shape[1]}")
        kv_pages_bytes = kv_cache.view(torch.uint8)
        if not kv_pages_bytes.is_contiguous() and kv_pages_bytes.stride(-1) != 1:
            raise ValueError(
                "DSv4 raw kv_cache pages must be contiguous within each page; "
                f"got stride={tuple(kv_pages_bytes.stride())}"
            )
    else:
        raise ValueError(f"DSv4 kv_cache must be raw 2-D pages or cosmetic 4-D pages, got {tuple(kv_cache.shape)}")
    return _view_last_dim_as_u32(kv_pages_bytes)


@cute.jit
def _stage_q_u32_block(
    q_u32: cute.Tensor,
    q_idx: Int32,
    head_tile_start: Int32,
    base_u32: Int32,
    vecs_per_row: Int32,
    row_stride_128b: Int32,
    q_base_addr: Int32,
    lane: Int32,
):
    linear = lane
    total = Int32(_MLA_HEADS_PER_TILE) * vecs_per_row
    num_heads = Int32(q_u32.shape[1])
    while linear < total:
        row = linear // vecs_per_row
        vec_idx = linear - row * vecs_per_row
        head_idx = head_tile_start + row
        dst_addr = _smem_addr_from_b128_offset(
            q_base_addr,
            _permuted_offset_128b(row, vec_idx, row_stride_128b),
        )
        v0 = Uint32(0)
        v1 = Uint32(0)
        v2 = Uint32(0)
        v3 = Uint32(0)
        if head_idx < num_heads:
            src_u32 = base_u32 + vec_idx * Int32(4)
            v0 = Uint32(q_u32[q_idx, head_idx, src_u32 + Int32(0)])
            v1 = Uint32(q_u32[q_idx, head_idx, src_u32 + Int32(1)])
            v2 = Uint32(q_u32[q_idx, head_idx, src_u32 + Int32(2)])
            v3 = Uint32(q_u32[q_idx, head_idx, src_u32 + Int32(3)])
        st_shared_v4_u32(dst_addr, v0, v1, v2, v3)
        linear += Int32(_MLA_WARP_THREADS)


@cute.jit
def _stage_q_u32_block_async(
    q_u32: cute.Tensor,
    q_idx: Int32,
    head_tile_start: Int32,
    base_u32: Int32,
    vecs_per_row: Int32,
    row_stride_128b: Int32,
    q_base_addr: Int32,
    lane: Int32,
):
    linear = lane
    total = Int32(_MLA_HEADS_PER_TILE) * vecs_per_row
    num_heads = Int32(q_u32.shape[1])
    row_stride_u32 = Int32(q_u32.shape[2])
    q_row_stride_u32 = Int32(q_u32.shape[1]) * row_stride_u32
    while linear < total:
        row = linear // vecs_per_row
        vec_idx = linear - row * vecs_per_row
        head_idx = head_tile_start + row
        dst_addr = _smem_addr_from_b128_offset(
            q_base_addr,
            _permuted_offset_128b(row, vec_idx, row_stride_128b),
        )
        valid = Int32(0)
        safe_head_idx = Int32(0)
        if head_idx < num_heads:
            valid = Int32(1)
            safe_head_idx = head_idx
        src_u32 = base_u32 + vec_idx * Int32(4)
        _cp_async_load_128b_pred(
            dst_addr,
            get_ptr_as_int64(
                q_u32,
                q_idx * q_row_stride_u32 + safe_head_idx * row_stride_u32 + src_u32,
            ),
            valid,
        )
        linear += Int32(_MLA_WARP_THREADS)


@cute.jit
def _stage_kv_u32_block(
    kv_pages_u32: cute.Tensor,
    sTokenIdx: cute.Tensor,
    base_u32: Int32,
    vecs_per_row: Int32,
    row_stride_128b: Int32,
    kv_base_addr: Int32,
    num_kv: Int32,
    lane: Int32,
):
    linear = lane
    total = Int32(_MLA_TOKEN_TILE) * vecs_per_row
    page_block = _page_major_page_block(kv_pages_u32)
    while linear < total:
        row = linear // vecs_per_row
        vec_idx = linear - row * vecs_per_row
        token_idx = Int32(sTokenIdx[row])
        dst_addr = _smem_addr_from_b128_offset(
            kv_base_addr,
            _permuted_offset_128b(row, vec_idx, row_stride_128b),
        )
        v0 = Uint32(0)
        v1 = Uint32(0)
        v2 = Uint32(0)
        v3 = Uint32(0)
        if token_idx >= Int32(0) and token_idx < num_kv:
            page_idx, token_u32 = _page_major_token_u32_offset(token_idx, page_block, base_u32)
            src_u32 = token_u32 + vec_idx * Int32(4)
            v0 = Uint32(kv_pages_u32[page_idx, src_u32 + Int32(0)])
            v1 = Uint32(kv_pages_u32[page_idx, src_u32 + Int32(1)])
            v2 = Uint32(kv_pages_u32[page_idx, src_u32 + Int32(2)])
            v3 = Uint32(kv_pages_u32[page_idx, src_u32 + Int32(3)])
        st_shared_v4_u32(dst_addr, v0, v1, v2, v3)
        linear += Int32(_MLA_WARP_THREADS)


@cute.jit
def _stage_kv_u32_block_async(
    kv_pages_u32: cute.Tensor,
    sTokenIdx: cute.Tensor,
    base_u32: Int32,
    vecs_per_row: Int32,
    row_stride_128b: Int32,
    kv_base_addr: Int32,
    num_kv: Int32,
    lane: Int32,
):
    linear = lane
    total = Int32(_MLA_TOKEN_TILE) * vecs_per_row
    page_stride_u32 = Int32(kv_pages_u32.shape[1])
    page_block = _page_major_page_block(kv_pages_u32)
    while linear < total:
        row = linear // vecs_per_row
        vec_idx = linear - row * vecs_per_row
        token_idx = Int32(sTokenIdx[row])
        dst_addr = _smem_addr_from_b128_offset(
            kv_base_addr,
            _permuted_offset_128b(row, vec_idx, row_stride_128b),
        )
        valid = Int32(0)
        safe_page_idx = Int32(0)
        safe_token_u32 = Int32(0)
        if token_idx >= Int32(0):
            if token_idx < num_kv:
                valid = Int32(1)
                safe_page_idx, safe_token_u32 = _page_major_token_u32_offset(
                    token_idx,
                    page_block,
                    base_u32,
                )
        src_u32 = safe_token_u32 + vec_idx * Int32(4)
        if valid != Int32(0):
            _cp_async_load_128b_pred(
                dst_addr,
                get_ptr_as_int64(kv_pages_u32, safe_page_idx * page_stride_u32 + src_u32),
                valid,
            )
        else:
            # Predicated-off cp.async does not touch the destination shared
            # memory.  Sparse decode tail tiles often contain inactive token
            # lanes; stale BF16 RoPE data there can be NaN, and tensor cores
            # propagate 0 * NaN during PV.  Explicitly clear invalid slots.
            st_shared_v4_u32(dst_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        linear += Int32(_MLA_WARP_THREADS)


@cute.jit
def _stage_kv_bf16_block(
    kv_pages_u32: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    base_u32: Int32,
    vecs_per_row: Int32,
    row_stride_128b: Int32,
    kv_base_addr: Int32,
    num_kv: Int32,
    lane: Int32,
):
    linear = lane
    total = Int32(_MLA_TOKEN_TILE) * vecs_per_row
    page_block = _page_major_page_block(kv_pages_u32)
    while linear < total:
        row = linear // vecs_per_row
        vec_idx = linear - row * vecs_per_row
        token_idx = Int32(sTokenIdx[row])
        dst_addr = _smem_addr_from_b128_offset(
            kv_base_addr,
            _permuted_offset_128b(row, vec_idx, row_stride_128b),
        )
        v0 = Uint32(0)
        v1 = Uint32(0)
        v2 = Uint32(0)
        v3 = Uint32(0)
        if token_idx >= Int32(0) and token_idx < num_kv:
            scale_bf2 = broadcast_f32_to_bfloat2(Float32(sScale[row]))
            page_idx, token_u32 = _page_major_token_u32_offset(token_idx, page_block, base_u32)
            src_u32 = token_u32 + vec_idx * Int32(2)
            raw0 = Uint32(kv_pages_u32[page_idx, src_u32 + Int32(0)])
            raw1 = Uint32(kv_pages_u32[page_idx, src_u32 + Int32(1)])
            v0, v1 = fp8x4_e4m3_to_bfloat2x2(raw0)
            v2, v3 = fp8x4_e4m3_to_bfloat2x2(raw1)
            v0 = bfloat2_mul(v0, scale_bf2)
            v1 = bfloat2_mul(v1, scale_bf2)
            v2 = bfloat2_mul(v2, scale_bf2)
            v3 = bfloat2_mul(v3, scale_bf2)
        st_shared_v4_u32(dst_addr, v0, v1, v2, v3)
        linear += Int32(_MLA_WARP_THREADS)


@cute.jit
def _literal_qk_mma_into_sfrag_mxfp8_raw(
    s_frag: cute.Tensor,
    q_base_addr: Int32,
    k_base_addr: Int32,
    lane: Int32,
    row_base: Int32,
    num_mma_q: Int32,
    num_mma_kv: Int32,
    num_mma_d_qk: Int32,
    upcast_stride_q: Int32,
    upcast_stride_k: Int32,
):
    unit_scale = Uint32(0x7F7F7F7F)
    mask16 = Uint32(0xFFFF)
    shift16 = Uint32(16)
    q_offset = _permuted_offset_128b(
        lane % Int32(16),
        lane // Int32(16),
        upcast_stride_q,
    )
    k_offset = _permuted_offset_128b(
        row_base + Int32(8) * (lane // Int32(16)) + lane % Int32(8),
        (lane % Int32(16)) // Int32(8),
        upcast_stride_k,
    )
    for mma_pair in cutlass.range_constexpr(num_mma_d_qk // 2):
        a_regs_k0 = cute.make_rmem_tensor(
            cute.make_layout((num_mma_q, 4), stride=(4, 1)),
            Uint32,
        )
        q_regs = cute.make_rmem_tensor(
            cute.make_layout((num_mma_q, 4), stride=(4, 1)),
            Uint32,
        )

        q_offset_cur = q_offset
        for mma_q in cutlass.range_constexpr(num_mma_q):
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(_smem_addr_from_b128_offset(q_base_addr, q_offset_cur))
            a_regs_k0[mma_q, 0] = a0
            a_regs_k0[mma_q, 1] = a1
            a_regs_k0[mma_q, 2] = a2
            a_regs_k0[mma_q, 3] = a3
            q_offset_cur = _advance_offset_by_row_128b(q_offset_cur, 16, upcast_stride_q)

        mma_d0 = mma_pair * 2
        q_offset_mid = _advance_offset_by_column_128b_2(q_offset_cur, mma_d0) - Int32(
            num_mma_q * 16 * upcast_stride_q
        )
        q_offset_cur = q_offset_mid
        for mma_q in cutlass.range_constexpr(num_mma_q):
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(_smem_addr_from_b128_offset(q_base_addr, q_offset_cur))
            q_regs[mma_q, 0] = (cvt_bf16x2_to_e4m3x2(a_regs_k0[mma_q, 0]) & mask16) | (
                (cvt_bf16x2_to_e4m3x2(a_regs_k0[mma_q, 2]) & mask16) << shift16
            )
            q_regs[mma_q, 1] = (cvt_bf16x2_to_e4m3x2(a_regs_k0[mma_q, 1]) & mask16) | (
                (cvt_bf16x2_to_e4m3x2(a_regs_k0[mma_q, 3]) & mask16) << shift16
            )
            q_regs[mma_q, 2] = (cvt_bf16x2_to_e4m3x2(a0) & mask16) | (
                (cvt_bf16x2_to_e4m3x2(a2) & mask16) << shift16
            )
            q_regs[mma_q, 3] = (cvt_bf16x2_to_e4m3x2(a1) & mask16) | (
                (cvt_bf16x2_to_e4m3x2(a3) & mask16) << shift16
            )
            q_offset_cur = _advance_offset_by_row_128b(q_offset_cur, 16, upcast_stride_q)
        q_offset = _advance_offset_by_column_128b_2(q_offset_cur, mma_d0 + 1) - Int32(
            num_mma_q * 16 * upcast_stride_q
        )

        k_offset_cur = k_offset
        for mma_kv in cutlass.range_constexpr(num_mma_kv):
            b0_k0, b1_k0 = ldmatrix_m8n8x4_left_half_b16(
                _smem_addr_from_b128_offset(k_base_addr, k_offset_cur)
            )
            b0_k1, b1_k1 = ldmatrix_m8n8x4_right_half_b16(
                _smem_addr_from_b128_offset(k_base_addr, k_offset_cur)
            )
            b0_k0 = frag_layout_swizzle_16b_to_8b(b0_k0)
            b1_k0 = frag_layout_swizzle_16b_to_8b(b1_k0)
            b0_k1 = frag_layout_swizzle_16b_to_8b(b0_k1)
            b1_k1 = frag_layout_swizzle_16b_to_8b(b1_k1)
            k_offset_cur = _advance_offset_by_row_128b(k_offset_cur, 16, upcast_stride_k)

            for mma_q in cutlass.range_constexpr(num_mma_q):
                d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                    s_frag[mma_q, mma_kv, 0],
                    s_frag[mma_q, mma_kv, 1],
                    s_frag[mma_q, mma_kv, 2],
                    s_frag[mma_q, mma_kv, 3],
                    q_regs[mma_q, 0],
                    q_regs[mma_q, 1],
                    q_regs[mma_q, 2],
                    q_regs[mma_q, 3],
                    b0_k0,
                    b0_k1,
                    unit_scale,
                    unit_scale,
                )
                d4, d5, d6, d7 = mxfp8_mma_m16n8k32_f32_e4m3(
                    s_frag[mma_q, mma_kv, 4],
                    s_frag[mma_q, mma_kv, 5],
                    s_frag[mma_q, mma_kv, 6],
                    s_frag[mma_q, mma_kv, 7],
                    q_regs[mma_q, 0],
                    q_regs[mma_q, 1],
                    q_regs[mma_q, 2],
                    q_regs[mma_q, 3],
                    b1_k0,
                    b1_k1,
                    unit_scale,
                    unit_scale,
                )
                s_frag[mma_q, mma_kv, 0] = d0
                s_frag[mma_q, mma_kv, 1] = d1
                s_frag[mma_q, mma_kv, 2] = d2
                s_frag[mma_q, mma_kv, 3] = d3
                s_frag[mma_q, mma_kv, 4] = d4
                s_frag[mma_q, mma_kv, 5] = d5
                s_frag[mma_q, mma_kv, 6] = d6
                s_frag[mma_q, mma_kv, 7] = d7

        k_offset = _advance_offset_by_column_128b_2(k_offset_cur, mma_pair) - Int32(
            num_mma_kv * 16 * upcast_stride_k
        )


@cute.jit
def _literal_qk_mma_into_sfrag_bf16(
    s_frag: cute.Tensor,
    q_base_addr: Int32,
    k_base_addr: Int32,
    lane: Int32,
    row_base: Int32,
    num_mma_q: Int32,
    num_mma_kv: Int32,
    num_mma_d_qk: Int32,
    upcast_stride_q: Int32,
    upcast_stride_k: Int32,
):
    for mma_d in cutlass.range_constexpr(num_mma_d_qk):
        a_regs = cute.make_rmem_tensor(
            cute.make_layout((num_mma_q, 4), stride=(4, 1)),
            Uint32,
        )
        for mma_q in cutlass.range_constexpr(num_mma_q):
            q_row = lane % Int32(16)
            q_col = mma_d * 2 + lane // Int32(16)
            q_offset = _permuted_offset_128b(q_row, q_col, upcast_stride_q)
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(_smem_addr_from_b128_offset(q_base_addr, q_offset))
            a_regs[mma_q, 0] = a0
            a_regs[mma_q, 1] = a1
            a_regs[mma_q, 2] = a2
            a_regs[mma_q, 3] = a3

        for mma_kv in cutlass.range_constexpr(num_mma_kv):
            k_row = row_base + mma_kv * 16 + Int32(8) * (lane // Int32(16)) + lane % Int32(8)
            k_col = mma_d * 2 + (lane % Int32(16)) // Int32(8)
            k_offset = _permuted_offset_128b(k_row, k_col, upcast_stride_k)
            b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(_smem_addr_from_b128_offset(k_base_addr, k_offset))

            for mma_q in cutlass.range_constexpr(num_mma_q):
                d0, d1, d2, d3, d4, d5, d6, d7 = bf16_mma_m16n16k16_f32(
                    s_frag[mma_q, mma_kv, 0],
                    s_frag[mma_q, mma_kv, 1],
                    s_frag[mma_q, mma_kv, 2],
                    s_frag[mma_q, mma_kv, 3],
                    s_frag[mma_q, mma_kv, 4],
                    s_frag[mma_q, mma_kv, 5],
                    s_frag[mma_q, mma_kv, 6],
                    s_frag[mma_q, mma_kv, 7],
                    a_regs[mma_q, 0],
                    a_regs[mma_q, 1],
                    a_regs[mma_q, 2],
                    a_regs[mma_q, 3],
                    b0,
                    b1,
                    b2,
                    b3,
                )
                s_frag[mma_q, mma_kv, 0] = d0
                s_frag[mma_q, mma_kv, 1] = d1
                s_frag[mma_q, mma_kv, 2] = d2
                s_frag[mma_q, mma_kv, 3] = d3
                s_frag[mma_q, mma_kv, 4] = d4
                s_frag[mma_q, mma_kv, 5] = d5
                s_frag[mma_q, mma_kv, 6] = d6
                s_frag[mma_q, mma_kv, 7] = d7


@cute.jit
def _zero_score_frag(score_frag: cute.Tensor):
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            score_frag[0, mma_kv, reg_id] = Float32(0.0)


@cute.jit
def _zero_output_frag(o_frag: cute.Tensor):
    for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
        for reg_id in cutlass.range_constexpr(8):
            o_frag[0, mma_d, reg_id] = Float32(0.0)


@cute.jit
def _accumulate_scaled_score_frag(
    dst_frag: cute.Tensor,
    src_frag: cute.Tensor,
    sScale: cute.Tensor,
    scale_base: Int32,
    lane: Int32,
):
    lane_pair_base = Int32(2) * (lane % Int32(4))
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            dst_frag[0, mma_kv, reg_id] = Float32(
                dst_frag[0, mma_kv, reg_id]
                + src_frag[0, mma_kv, reg_id] * Float32(sScale[scale_base + token_local])
            )


@cute.jit
def _compute_score_tile_scaled(
    score_frag: cute.Tensor,
    q_u32: cute.Tensor,
    kv_rows_u32: cute.Tensor,
    kv_scales: cute.Tensor,
    page_table_1: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    q_base_addr: Int32,
    kv_base_addr: Int32,
    q_idx: Int32,
    head_tile_start: Int32,
    token_base: Int32,
    token_end: Int32,
    sm_scale_log2: Float32,
    lane: Int32,
    qk_bf16: bool,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    num_heads = Int32(q_u32.shape[1])
    num_kv = _page_major_num_tokens(kv_rows_u32)
    tile_tokens = token_end - token_base

    _stage_token_indices(page_table_1, sTokenIdx, q_idx, token_base, token_end, lane)
    cute.arch.sync_threads()

    _zero_score_frag(score_frag)
    frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))

    for group_idx in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        _stage_q_u32_block(
            q_u32,
            q_idx,
            head_tile_start,
            Int32(group_idx * _MLA_NOPE_GROUP_Q_U32),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            q_base_addr,
            lane,
        )
        _stage_token_scales(kv_scales, sTokenIdx, sScale, Int32(group_idx), num_kv, lane)
        _stage_kv_u32_block(
            kv_rows_u32,
            sTokenIdx,
            Int32(_MLA_NOPE_U32_OFFSET + group_idx * _MLA_NOPE_GROUP_KV_U32),
            Int32(_MLA_NOPE_GROUP_KV_VECS),
            Int32(_MLA_NOPE_GROUP_KV_VECS),
            kv_base_addr,
            num_kv,
            lane,
        )
        cute.arch.sync_threads()

        frag_tmp = cute.make_rmem_tensor(frag_layout, Float32)
        _zero_score_frag(frag_tmp)
        if cutlass.const_expr(
            qk_bf16 or os.environ.get("B12X_MLA_DEBUG_QK_BF16", "0") == "1"
        ):
            _stage_kv_bf16_block(
                kv_rows_u32,
                sTokenIdx,
                sScale,
                Int32(_MLA_NOPE_U32_OFFSET + group_idx * _MLA_NOPE_GROUP_KV_U32),
                Int32(_MLA_NOPE_GROUP_KV_BF16_VECS),
                Int32(_MLA_NOPE_GROUP_KV_BF16_VECS),
                kv_base_addr,
                num_kv,
                lane,
            )
            cute.arch.sync_threads()
            _literal_qk_mma_into_sfrag_bf16(
                frag_tmp,
                q_base_addr,
                kv_base_addr,
                lane,
                Int32(0),
                Int32(1),
                Int32(_MLA_NUM_MMA_KV),
                Int32(_MLA_NOPE_QK_NUM_MMA_D),
                Int32(_MLA_NOPE_GROUP_Q_VECS),
                Int32(_MLA_NOPE_GROUP_KV_BF16_VECS),
            )
            for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
                for reg_id in cutlass.range_constexpr(8):
                    score_frag[0, mma_kv, reg_id] = Float32(
                        score_frag[0, mma_kv, reg_id] + frag_tmp[0, mma_kv, reg_id]
                    )
        else:
            _literal_qk_mma_into_sfrag_mxfp8_raw(
                frag_tmp,
                q_base_addr,
                kv_base_addr,
                lane,
                Int32(0),
                Int32(1),
                Int32(_MLA_NUM_MMA_KV),
                Int32(_MLA_NOPE_QK_NUM_MMA_D),
                Int32(_MLA_NOPE_GROUP_Q_VECS),
                Int32(_MLA_NOPE_GROUP_KV_VECS),
            )
            _accumulate_scaled_score_frag(score_frag, frag_tmp, sScale, Int32(0), lane)
        cute.arch.sync_threads()

    _stage_q_u32_block(
        q_u32,
        q_idx,
        head_tile_start,
        Int32(_MLA_NOPE_DIM // 2),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
        q_base_addr,
        lane,
    )
    _stage_kv_u32_block(
        kv_rows_u32,
        sTokenIdx,
        Int32(_MLA_ROPE_U32_OFFSET),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
        kv_base_addr,
        num_kv,
        lane,
    )
    cute.arch.sync_threads()

    frag_rope = cute.make_rmem_tensor(frag_layout, Float32)
    _zero_score_frag(frag_rope)
    _literal_qk_mma_into_sfrag_bf16(
        frag_rope,
        q_base_addr,
        kv_base_addr,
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
            head_local = lane_group + Int32(8) * row_slot
            head_idx = head_tile_start + head_local
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            token_idx = Int32(sTokenIdx[token_local])
            valid = token_local < tile_tokens
            if valid:
                # Default to the legacy 3cf DSv4 contract. The b23 finite
                # zero-score sentinel policy is retained as an explicit opt-in.
                if cutlass.const_expr(
                    os.environ.get(_ENV_ACTIVE_SENTINEL_ZERO, "0").strip().lower()
                    not in _ENV_TRUE_VALUES
                ):
                    valid = valid and token_idx >= Int32(0)
            if valid:
                valid = valid and token_idx < num_kv
            if valid:
                valid = valid and head_idx < num_heads
            score_frag[0, mma_kv, reg_id] = (
                Float32(score_frag[0, mma_kv, reg_id] * sm_scale_log2)
                if valid
                else Float32(-Float32.inf)
            )
    cute.arch.sync_threads()


@cute.jit
def _update_softmax_stats_b2(
    score_frag: cute.Tensor,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    o_rescale_frag: cute.Tensor,
):
    for row_slot in cutlass.range_constexpr(2):
        m_prev = Float32(m_frag[0, row_slot])
        m_new = Float32(m_prev)
        for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
            m_local = attention_utils.fmax(
                attention_utils.fmax(
                    score_frag[0, mma_kv, row_slot * 2 + 0],
                    score_frag[0, mma_kv, row_slot * 2 + 1],
                ),
                attention_utils.fmax(
                    score_frag[0, mma_kv, row_slot * 2 + 4],
                    score_frag[0, mma_kv, row_slot * 2 + 5],
                ),
            )
            m_new = attention_utils.fmax(m_new, m_local)
        m_new = attention_utils.fmax(m_new, cute.arch.shuffle_sync_bfly(m_new, offset=2))
        m_new = attention_utils.fmax(m_new, cute.arch.shuffle_sync_bfly(m_new, offset=1))

        scale_term = (
            Float32(1.0)
            if m_prev == -Float32.inf
            else _exp2_approx_ftz_f32(m_prev - m_new)
        )
        o_rescale_frag[0, row_slot] = scale_term
        # d_frag is stored as the 4-lane reduced total on every lane in the row group.
        # Divide by 4 before the next reduction so we do not re-count the prior state.
        d_acc = Float32(d_frag[0, row_slot] * scale_term * Float32(0.25))
        for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
            p0 = (
                Float32(0.0)
                if m_new == -Float32.inf
                else _exp2_approx_ftz_f32(score_frag[0, mma_kv, row_slot * 2 + 0] - m_new)
            )
            p1 = (
                Float32(0.0)
                if m_new == -Float32.inf
                else _exp2_approx_ftz_f32(score_frag[0, mma_kv, row_slot * 2 + 1] - m_new)
            )
            p2 = (
                Float32(0.0)
                if m_new == -Float32.inf
                else _exp2_approx_ftz_f32(score_frag[0, mma_kv, row_slot * 2 + 4] - m_new)
            )
            p3 = (
                Float32(0.0)
                if m_new == -Float32.inf
                else _exp2_approx_ftz_f32(score_frag[0, mma_kv, row_slot * 2 + 5] - m_new)
            )
            d_acc = Float32(d_acc + p0 + p1 + p2 + p3)
        d_acc = Float32(d_acc + cute.arch.shuffle_sync_bfly(d_acc, offset=2))
        d_acc = Float32(d_acc + cute.arch.shuffle_sync_bfly(d_acc, offset=1))
        m_frag[0, row_slot] = Float32(m_new)
        d_frag[0, row_slot] = Float32(d_acc)


@cute.jit
def _fill_normalized_p_frag_from_scores(
    p_frag: cute.Tensor,
    score_frag: cute.Tensor,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
):
    del d_frag
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for row_slot in cutlass.range_constexpr(2):
            m_scaled = Float32(m_frag[0, row_slot])
            p0 = (
                Float32(0.0)
                if m_scaled == -Float32.inf
                else Float32(_exp2_approx_ftz_f32(score_frag[0, mma_kv, row_slot * 2 + 0] - m_scaled))
            )
            p1 = (
                Float32(0.0)
                if m_scaled == -Float32.inf
                else Float32(_exp2_approx_ftz_f32(score_frag[0, mma_kv, row_slot * 2 + 1] - m_scaled))
            )
            p2 = (
                Float32(0.0)
                if m_scaled == -Float32.inf
                else Float32(_exp2_approx_ftz_f32(score_frag[0, mma_kv, row_slot * 2 + 4] - m_scaled))
            )
            p3 = (
                Float32(0.0)
                if m_scaled == -Float32.inf
                else Float32(_exp2_approx_ftz_f32(score_frag[0, mma_kv, row_slot * 2 + 5] - m_scaled))
            )
            p_frag[0, mma_kv, row_slot + 0] = pack_f32x2_to_bfloat2(p0, p1)
            p_frag[0, mma_kv, row_slot + 2] = pack_f32x2_to_bfloat2(p2, p3)


@cute.jit
def _literal_pv_mma_into_ofrag_mxfp8_scaled(
    o_frag: cute.Tensor,
    p_frag: cute.Tensor,
    v_base_addr: Int32,
    sScale: cute.Tensor,
    scale_base: Int32,
    pv_scale: Float32,
    v_stride_128b: Int32,
    lane: Int32,
):
    mask16 = Uint32(0xFFFF)
    shift16 = Uint32(16)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    del pv_scale

    scale01_k0 = pack_f32x2_to_bfloat2(
        Float32(sScale[scale_base + lane_pair_base + Int32(0)]),
        Float32(sScale[scale_base + lane_pair_base + Int32(1)]),
    )
    scale89_k0 = pack_f32x2_to_bfloat2(
        Float32(sScale[scale_base + lane_pair_base + Int32(8)]),
        Float32(sScale[scale_base + lane_pair_base + Int32(9)]),
    )
    scale01_k1 = pack_f32x2_to_bfloat2(
        Float32(sScale[scale_base + lane_pair_base + Int32(16)]),
        Float32(sScale[scale_base + lane_pair_base + Int32(17)]),
    )
    scale89_k1 = pack_f32x2_to_bfloat2(
        Float32(sScale[scale_base + lane_pair_base + Int32(24)]),
        Float32(sScale[scale_base + lane_pair_base + Int32(25)]),
    )

    a00 = bfloat2_mul(p_frag[0, 0, 0], scale01_k0)
    a10 = bfloat2_mul(p_frag[0, 0, 1], scale01_k0)
    a80 = bfloat2_mul(p_frag[0, 0, 2], scale89_k0)
    a90 = bfloat2_mul(p_frag[0, 0, 3], scale89_k0)
    a16 = bfloat2_mul(p_frag[0, 1, 0], scale01_k1)
    a17 = bfloat2_mul(p_frag[0, 1, 1], scale01_k1)
    a24 = bfloat2_mul(p_frag[0, 1, 2], scale89_k1)
    a25 = bfloat2_mul(p_frag[0, 1, 3], scale89_k1)

    sfa0 = cvt_f32_to_ue8m0(
        bfloat2_hmax_to_f32(
            bfloat2_hmax2(
                bfloat2_hmax2(
                    bfloat2_hmax2(
                        bfloat2_habs2(a00),
                        bfloat2_habs2(a10),
                    ),
                    bfloat2_hmax2(
                        bfloat2_habs2(a80),
                        bfloat2_habs2(a90),
                    ),
                ),
                bfloat2_hmax2(
                    bfloat2_hmax2(
                        bfloat2_habs2(a16),
                        bfloat2_habs2(a17),
                    ),
                    bfloat2_hmax2(
                        bfloat2_habs2(a24),
                        bfloat2_habs2(a25),
                    ),
                ),
            )
        )
    )
    inv_sfa0 = broadcast_f32_to_bfloat2(ue8m0_to_output_scale(sfa0))
    sfa = Uint32(sfa0)
    unit_scale = Uint32(0x7F)

    a_regs = cute.make_rmem_tensor(
        cute.make_layout((1, 4), stride=(4, 1)),
        Uint32,
    )
    a_regs[0, 0] = (cvt_bf16x2_to_e4m3x2(bfloat2_mul(a00, inv_sfa0)) & mask16) | (
        (cvt_bf16x2_to_e4m3x2(bfloat2_mul(a80, inv_sfa0)) & mask16) << shift16
    )
    a_regs[0, 1] = (cvt_bf16x2_to_e4m3x2(bfloat2_mul(a10, inv_sfa0)) & mask16) | (
        (cvt_bf16x2_to_e4m3x2(bfloat2_mul(a90, inv_sfa0)) & mask16) << shift16
    )
    a_regs[0, 2] = (cvt_bf16x2_to_e4m3x2(bfloat2_mul(a16, inv_sfa0)) & mask16) | (
        (cvt_bf16x2_to_e4m3x2(bfloat2_mul(a24, inv_sfa0)) & mask16) << shift16
    )
    a_regs[0, 3] = (cvt_bf16x2_to_e4m3x2(bfloat2_mul(a17, inv_sfa0)) & mask16) | (
        (cvt_bf16x2_to_e4m3x2(bfloat2_mul(a25, inv_sfa0)) & mask16) << shift16
    )

    v_offset = _permuted_offset_128b(
        lane % Int32(16),
        lane // Int32(16),
        v_stride_128b,
    )
    v_offset_k0 = v_offset
    v_offset_k1 = _advance_offset_by_row_128b(v_offset, 16, v_stride_128b)
    for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
        b0_k0 = Uint32(0)
        b1_k0 = Uint32(0)
        b0_k1 = Uint32(0)
        b1_k1 = Uint32(0)
        if mma_d % 2 == 0:
            b0_k0, b1_k0 = ldmatrix_m8n8x4_trans_left_half_b16(
                _smem_addr_from_b128_offset(v_base_addr, v_offset_k0)
            )
            b0_k1, b1_k1 = ldmatrix_m8n8x4_trans_left_half_b16(
                _smem_addr_from_b128_offset(v_base_addr, v_offset_k1)
            )
        else:
            b0_k0, b1_k0 = ldmatrix_m8n8x4_trans_right_half_b16(
                _smem_addr_from_b128_offset(v_base_addr, v_offset_k0)
            )
            b0_k1, b1_k1 = ldmatrix_m8n8x4_trans_right_half_b16(
                _smem_addr_from_b128_offset(v_base_addr, v_offset_k1)
            )
        b0_k0 = frag_layout_swizzle_16b_to_8b_trans(b0_k0)
        b1_k0 = frag_layout_swizzle_16b_to_8b_trans(b1_k0)
        b0_k1 = frag_layout_swizzle_16b_to_8b_trans(b0_k1)
        b1_k1 = frag_layout_swizzle_16b_to_8b_trans(b1_k1)
        b01_k0 = byte_perm(b0_k0, b1_k0, Int32(0x5410))
        b23_k0 = byte_perm(b0_k0, b1_k0, Int32(0x7632))
        b01_k1 = byte_perm(b0_k1, b1_k1, Int32(0x5410))
        b23_k1 = byte_perm(b0_k1, b1_k1, Int32(0x7632))

        d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
            o_frag[0, mma_d, 0],
            o_frag[0, mma_d, 1],
            o_frag[0, mma_d, 2],
            o_frag[0, mma_d, 3],
            a_regs[0, 0],
            a_regs[0, 1],
            a_regs[0, 2],
            a_regs[0, 3],
            b01_k0,
            b01_k1,
            sfa,
            unit_scale,
        )
        d4, d5, d6, d7 = mxfp8_mma_m16n8k32_f32_e4m3(
            o_frag[0, mma_d, 4],
            o_frag[0, mma_d, 5],
            o_frag[0, mma_d, 6],
            o_frag[0, mma_d, 7],
            a_regs[0, 0],
            a_regs[0, 1],
            a_regs[0, 2],
            a_regs[0, 3],
            b23_k0,
            b23_k1,
            sfa,
            unit_scale,
        )
        o_frag[0, mma_d, 0] = d0
        o_frag[0, mma_d, 1] = d1
        o_frag[0, mma_d, 2] = d2
        o_frag[0, mma_d, 3] = d3
        o_frag[0, mma_d, 4] = d4
        o_frag[0, mma_d, 5] = d5
        o_frag[0, mma_d, 6] = d6
        o_frag[0, mma_d, 7] = d7
        if mma_d % 2 == 1:
            v_offset_k0 = _advance_offset_by_column_128b_2(v_offset_k0, mma_d // 2)
            v_offset_k1 = _advance_offset_by_column_128b_2(v_offset_k1, mma_d // 2)


@cute.jit
def _literal_pv_mma_into_ofrag_fp8_raw_scaled(
    o_frag: cute.Tensor,
    p_frag: cute.Tensor,
    v_base_addr: Int32,
    sScale: cute.Tensor,
    scale_base: Int32,
    v_stride_128b: Int32,
    lane: Int32,
):
    lane_pair_base = Int32(2) * (lane % Int32(4))

    scale01_k0 = pack_f32x2_to_bfloat2(
        Float32(sScale[scale_base + lane_pair_base + Int32(0)]),
        Float32(sScale[scale_base + lane_pair_base + Int32(1)]),
    )
    scale89_k0 = pack_f32x2_to_bfloat2(
        Float32(sScale[scale_base + lane_pair_base + Int32(8)]),
        Float32(sScale[scale_base + lane_pair_base + Int32(9)]),
    )
    scale01_k1 = pack_f32x2_to_bfloat2(
        Float32(sScale[scale_base + lane_pair_base + Int32(16)]),
        Float32(sScale[scale_base + lane_pair_base + Int32(17)]),
    )
    scale89_k1 = pack_f32x2_to_bfloat2(
        Float32(sScale[scale_base + lane_pair_base + Int32(24)]),
        Float32(sScale[scale_base + lane_pair_base + Int32(25)]),
    )

    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        a_regs = cute.make_rmem_tensor(
            cute.make_layout((1, 4), stride=(4, 1)),
            Uint32,
        )
        scale01 = scale01_k0 if mma_kv == 0 else scale01_k1
        scale89 = scale89_k0 if mma_kv == 0 else scale89_k1
        a_regs[0, 0] = bfloat2_mul(p_frag[0, mma_kv, 0], scale01)
        a_regs[0, 1] = bfloat2_mul(p_frag[0, mma_kv, 1], scale01)
        a_regs[0, 2] = bfloat2_mul(p_frag[0, mma_kv, 2], scale89)
        a_regs[0, 3] = bfloat2_mul(p_frag[0, mma_kv, 3], scale89)

        v_offset_cur = _permuted_offset_128b(
            mma_kv * Int32(16) + lane % Int32(16),
            lane // Int32(16),
            v_stride_128b,
        )
        for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
            b_f8_0 = Uint32(0)
            b_f8_1 = Uint32(0)
            if mma_d % 2 == 0:
                b_f8_0, b_f8_1 = ldmatrix_m8n8x4_trans_left_half_b16(
                    _smem_addr_from_b128_offset(v_base_addr, v_offset_cur)
                )
            else:
                b_f8_0, b_f8_1 = ldmatrix_m8n8x4_trans_right_half_b16(
                    _smem_addr_from_b128_offset(v_base_addr, v_offset_cur)
                )
            b_f8_0 = frag_layout_swizzle_16b_to_8b_trans(b_f8_0)
            b_f8_1 = frag_layout_swizzle_16b_to_8b_trans(b_f8_1)
            b0, b1 = fp8x4_e4m3_to_bfloat2x2(b_f8_0)
            b2, b3 = fp8x4_e4m3_to_bfloat2x2(b_f8_1)
            tmp = b1
            b1 = b2
            b2 = tmp
            if mma_d % 2 == 1:
                v_offset_cur = _advance_offset_by_column_128b_2(v_offset_cur, mma_d // 2)
            d0, d1, d2, d3, d4, d5, d6, d7 = bf16_mma_m16n16k16_f32(
                o_frag[0, mma_d, 0],
                o_frag[0, mma_d, 1],
                o_frag[0, mma_d, 2],
                o_frag[0, mma_d, 3],
                o_frag[0, mma_d, 4],
                o_frag[0, mma_d, 5],
                o_frag[0, mma_d, 6],
                o_frag[0, mma_d, 7],
                a_regs[0, 0],
                a_regs[0, 1],
                a_regs[0, 2],
                a_regs[0, 3],
                b0,
                b1,
                b2,
                b3,
            )
            o_frag[0, mma_d, 0] = d0
            o_frag[0, mma_d, 1] = d1
            o_frag[0, mma_d, 2] = d2
            o_frag[0, mma_d, 3] = d3
            o_frag[0, mma_d, 4] = d4
            o_frag[0, mma_d, 5] = d5
            o_frag[0, mma_d, 6] = d6
            o_frag[0, mma_d, 7] = d7


@cute.jit
def _literal_pv_mma_into_ofrag_bf16(
    o_frag: cute.Tensor,
    p_frag: cute.Tensor,
    v_base_addr: Int32,
    v_stride_128b: Int32,
    lane: Int32,
):
    """Accumulate P @ V for a BF16 value group staged as token-major rows."""
    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        a0 = Uint32(p_frag[0, mma_kv, 0])
        a1 = Uint32(p_frag[0, mma_kv, 1])
        a2 = Uint32(p_frag[0, mma_kv, 2])
        a3 = Uint32(p_frag[0, mma_kv, 3])
        for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
            v_offset = _permuted_offset_128b(
                mma_kv * Int32(16) + lane % Int32(16),
                mma_d * Int32(2) + lane // Int32(16),
                v_stride_128b,
            )
            b0, b1, b2, b3 = ldmatrix_m8n8x4_trans_b16(
                _smem_addr_from_b128_offset(v_base_addr, v_offset)
            )
            d0, d1, d2, d3, d4, d5, d6, d7 = bf16_mma_m16n16k16_f32(
                o_frag[0, mma_d, 0],
                o_frag[0, mma_d, 1],
                o_frag[0, mma_d, 2],
                o_frag[0, mma_d, 3],
                o_frag[0, mma_d, 4],
                o_frag[0, mma_d, 5],
                o_frag[0, mma_d, 6],
                o_frag[0, mma_d, 7],
                a0,
                a1,
                a2,
                a3,
                b0,
                b1,
                b2,
                b3,
            )
            o_frag[0, mma_d, 0] = d0
            o_frag[0, mma_d, 1] = d1
            o_frag[0, mma_d, 2] = d2
            o_frag[0, mma_d, 3] = d3
            o_frag[0, mma_d, 4] = d4
            o_frag[0, mma_d, 5] = d5
            o_frag[0, mma_d, 6] = d6
            o_frag[0, mma_d, 7] = d7


@cute.jit
def _store_inert_output_tile(
    out_tensor: cute.Tensor,
    lse_tensor: cute.Tensor | None,
    out_row_idx: Int32,
    head_tile_start: Int32,
    lane: Int32,
):
    linear = lane
    total = Int32(_MLA_HEADS_PER_TILE * _MLA_OUTPUT_DIM)
    while linear < total:
        head_local = linear // Int32(_MLA_OUTPUT_DIM)
        dim_idx = linear - head_local * Int32(_MLA_OUTPUT_DIM)
        head_idx = head_tile_start + head_local
        if head_idx < Int32(out_tensor.shape[1]):
            out_tensor[out_row_idx, head_idx, dim_idx] = Float32(0.0).to(
                out_tensor.element_type
            )
        linear += Int32(_MLA_WARP_THREADS)

    if cutlass.const_expr(lse_tensor is not None):
        if lane % Int32(4) == Int32(0):
            lane_group = lane // Int32(4)
            for row_slot in cutlass.range_constexpr(2):
                head_local = lane_group + Int32(8) * row_slot
                head_idx = head_tile_start + head_local
                if head_idx < Int32(lse_tensor.shape[1]):
                    lse_tensor[out_row_idx, head_idx] = Float32(-Float32.inf)


@cute.jit
def _store_output_group(
    out_tensor: cute.Tensor,
    o_frag: cute.Tensor,
    d_frag: cute.Tensor,
    out_row_idx: Int32,
    head_tile_start: Int32,
    group_idx: Int32,
    lane: Int32,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    for row_slot in cutlass.range_constexpr(2):
        head_local = lane_group + Int32(8) * row_slot
        head_idx = head_tile_start + head_local
        if head_idx < Int32(out_tensor.shape[1]):
            reg_base = row_slot * 2
            inv_d = (
                Float32(0.0)
                if d_frag[0, row_slot] == Float32(0.0)
                else Float32(1.0) / Float32(d_frag[0, row_slot])
            )
            for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
                dim_base = group_idx * Int32(_MLA_GROUP_SIZE) + mma_d * Int32(16) + lane_pair_base
                out_tensor[out_row_idx, head_idx, dim_base + Int32(0)] = Float32(
                    o_frag[0, mma_d, reg_base + 0] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[out_row_idx, head_idx, dim_base + Int32(1)] = Float32(
                    o_frag[0, mma_d, reg_base + 1] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[out_row_idx, head_idx, dim_base + Int32(8)] = Float32(
                    o_frag[0, mma_d, reg_base + 4] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[out_row_idx, head_idx, dim_base + Int32(9)] = Float32(
                    o_frag[0, mma_d, reg_base + 5] * inv_d
                ).to(out_tensor.element_type)


@cute.jit
def _store_output_group_chunked(
    out_tensor: cute.Tensor,
    o_frag: cute.Tensor,
    d_frag: cute.Tensor,
    out_row_idx: Int32,
    out_chunk_idx: Int32,
    head_tile_start: Int32,
    group_idx: Int32,
    lane: Int32,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    for row_slot in cutlass.range_constexpr(2):
        head_local = lane_group + Int32(8) * row_slot
        head_idx = head_tile_start + head_local
        if head_idx < Int32(out_tensor.shape[1]):
            reg_base = row_slot * 2
            inv_d = (
                Float32(0.0)
                if d_frag[0, row_slot] == Float32(0.0)
                else Float32(1.0) / Float32(d_frag[0, row_slot])
            )
            for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
                dim_base = group_idx * Int32(_MLA_GROUP_SIZE) + mma_d * Int32(16) + lane_pair_base
                out_tensor[out_row_idx, head_idx, out_chunk_idx, dim_base + Int32(0)] = Float32(
                    o_frag[0, mma_d, reg_base + 0] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[out_row_idx, head_idx, out_chunk_idx, dim_base + Int32(1)] = Float32(
                    o_frag[0, mma_d, reg_base + 1] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[out_row_idx, head_idx, out_chunk_idx, dim_base + Int32(8)] = Float32(
                    o_frag[0, mma_d, reg_base + 4] * inv_d
                ).to(out_tensor.element_type)
                out_tensor[out_row_idx, head_idx, out_chunk_idx, dim_base + Int32(9)] = Float32(
                    o_frag[0, mma_d, reg_base + 5] * inv_d
                ).to(out_tensor.element_type)


@cute.jit
def _store_partial_lse(
    tmp_lse: cute.Tensor,
    partial_idx: Int32,
    head_tile_start: Int32,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    lane: Int32,
):
    if lane % Int32(4) == Int32(0):
        lane_group = lane // Int32(4)
        for row_slot in cutlass.range_constexpr(2):
            head_local = lane_group + Int32(8) * row_slot
            head_idx = head_tile_start + head_local
            if head_idx < Int32(tmp_lse.shape[1]):
                row_lse = Float32(-Float32.inf)
                if m_frag[0, row_slot] != -Float32.inf:
                    row_lse = Float32(m_frag[0, row_slot] + _log2_approx_ftz_f32(d_frag[0, row_slot]))
                tmp_lse[partial_idx, head_idx] = row_lse


@cute.jit
def _store_partial_lse_chunked(
    tmp_lse: cute.Tensor,
    out_row_idx: Int32,
    out_chunk_idx: Int32,
    head_tile_start: Int32,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    lane: Int32,
):
    if lane % Int32(4) == Int32(0):
        lane_group = lane // Int32(4)
        for row_slot in cutlass.range_constexpr(2):
            head_local = lane_group + Int32(8) * row_slot
            head_idx = head_tile_start + head_local
            if head_idx < Int32(tmp_lse.shape[1]):
                row_lse = Float32(-Float32.inf)
                if m_frag[0, row_slot] != -Float32.inf:
                    row_lse = Float32(
                        m_frag[0, row_slot] + _log2_approx_ftz_f32(d_frag[0, row_slot])
                    )
                tmp_lse[out_row_idx, head_idx, out_chunk_idx] = row_lse


@cute.jit
def _accumulate_scaled_output_frag(
    dst_frag: cute.Tensor,
    src_frag: cute.Tensor,
    scale: Float32,
):
    for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
        for reg_id in cutlass.range_constexpr(8):
            dst_frag[0, mma_d, reg_id] = Float32(dst_frag[0, mma_d, reg_id] + src_frag[0, mma_d, reg_id] * scale)


@cute.jit
def _run_staged_pv_group_into_target(
    target_frag: cute.Tensor,
    p_frag: cute.Tensor,
    sScale: cute.Tensor,
    group_base_addr: Int32,
    scale_base: Int32,
    tile_pv_scale: Float32,
    v_stride_128b: Int32,
    lane: Int32,
):
    if cutlass.const_expr(
        os.environ.get("B12X_MLA_ENABLE_MXFP8_PV", "0") != "1"
        or os.environ.get("B12X_MLA_DEBUG_PV_BF16", "0") == "1"
    ):
        _literal_pv_mma_into_ofrag_fp8_raw_scaled(
            target_frag,
            p_frag,
            group_base_addr,
            sScale,
            scale_base,
            v_stride_128b,
            lane,
        )
    else:
        _literal_pv_mma_into_ofrag_mxfp8_scaled(
            target_frag,
            p_frag,
            group_base_addr,
            sScale,
            scale_base,
            tile_pv_scale,
            v_stride_128b,
            lane,
        )


@cute.jit
def _accumulate_pv_groups_from_p_frag(
    o_frag0: cute.Tensor,
    o_frag1: cute.Tensor,
    o_frag2: cute.Tensor,
    o_frag3: cute.Tensor,
    p_frag: cute.Tensor,
    kv_rows_u32: cute.Tensor,
    kv_scales: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    kv_base_addr: Int32,
    lane: Int32,
):
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _stage_token_scales(
            kv_scales,
            sTokenIdx,
            sScale,
            group_idx,
            _page_major_num_tokens(kv_rows_u32),
            lane,
        )
        tile_output_scale = _warp_allreduce_max(Float32(sScale[lane]))
        tile_pv_scale = (
            Float32(0.0)
            if tile_output_scale == Float32(0.0)
            else cute.arch.rcp_approx(tile_output_scale)
        )
        _stage_kv_u32_block(
            kv_rows_u32,
            sTokenIdx,
            Int32(_MLA_NOPE_U32_OFFSET) + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
            Int32(_MLA_NOPE_GROUP_KV_VECS),
            Int32(_MLA_NOPE_GROUP_KV_VECS),
            kv_base_addr,
            _page_major_num_tokens(kv_rows_u32),
            lane,
        )
        cute.arch.sync_threads()
        tile_o_frag = cute.make_rmem_tensor(
            cute.make_layout((1, _MLA_VO_NUM_MMA_D, 8), stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1)),
            Float32,
        )
        _zero_output_frag(tile_o_frag)
        if cutlass.const_expr(
            os.environ.get("B12X_MLA_ENABLE_MXFP8_PV", "0") != "1"
            or os.environ.get("B12X_MLA_DEBUG_PV_BF16", "0") == "1"
        ):
            _literal_pv_mma_into_ofrag_fp8_raw_scaled(
                tile_o_frag,
                p_frag,
                kv_base_addr,
                sScale,
                Int32(0),
                Int32(_MLA_NOPE_GROUP_KV_VECS),
                lane,
            )
            accum_scale = Float32(1.0)
        else:
            _literal_pv_mma_into_ofrag_mxfp8_scaled(
                tile_o_frag,
                p_frag,
                kv_base_addr,
                sScale,
                Int32(0),
                tile_pv_scale,
                Int32(_MLA_NOPE_GROUP_KV_VECS),
                lane,
            )
            accum_scale = Float32(1.0)
        if cutlass.const_expr(block_offset == 0):
            _accumulate_scaled_output_frag(o_frag0, tile_o_frag, accum_scale)
        elif cutlass.const_expr(block_offset == 1):
            _accumulate_scaled_output_frag(o_frag1, tile_o_frag, accum_scale)
        elif cutlass.const_expr(block_offset == 2):
            _accumulate_scaled_output_frag(o_frag2, tile_o_frag, accum_scale)
        else:
            _accumulate_scaled_output_frag(o_frag3, tile_o_frag, accum_scale)
        cute.arch.sync_threads()


@cute.jit
def _compute_score_tile_scaled_from_staged_nope(
    score_frag: cute.Tensor,
    q_u32: cute.Tensor,
    kv_rows_u32: cute.Tensor,
    kv_scales: cute.Tensor,
    page_table_1: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    q_base_addr: Int32,
    kv_nope_base_addr: Int32,
    kv_rope_base_addr: Int32,
    q_idx: Int32,
    head_tile_start: Int32,
    token_base: Int32,
    token_end: Int32,
    sm_scale_log2: Float32,
    lane: Int32,
    extra_bf16_n16_cost: bool,
):
    lane_group = lane // Int32(4)
    lane_pair_base = Int32(2) * (lane % Int32(4))
    num_heads = Int32(q_u32.shape[1])
    num_kv = _page_major_num_tokens(kv_rows_u32)
    tile_tokens = token_end - token_base

    _stage_token_indices(page_table_1, sTokenIdx, q_idx, token_base, token_end, lane)
    cute.arch.sync_threads()
    _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _stage_q_u32_block_async(
            q_u32,
            q_idx,
            head_tile_start,
            group_idx * Int32(_MLA_NOPE_GROUP_Q_U32),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            q_base_addr + group_idx * Int32(_MLA_Q_NOPE_STAGE_BYTES),
            lane,
        )
    _stage_q_u32_block_async(
        q_u32,
        q_idx,
        head_tile_start,
        Int32(_MLA_NOPE_DIM // 2),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
        q_base_addr + Int32(_MLA_SCALE_GROUPS * _MLA_Q_NOPE_STAGE_BYTES),
        lane,
    )
    cute.arch.cp_async_commit_group()
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _stage_kv_u32_block_async(
            kv_rows_u32,
            sTokenIdx,
            Int32(_MLA_NOPE_U32_OFFSET) + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
            Int32(_MLA_NOPE_GROUP_KV_VECS),
            Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
            kv_nope_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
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
        kv_rope_base_addr,
        num_kv,
        lane,
    )
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()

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

    if cutlass.const_expr(extra_bf16_n16_cost):
        scratch_q_addr = q_base_addr
        scratch_k_addr = q_base_addr + Int32(_MLA_Q_NOPE_STAGE_BYTES)
        for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
            group_idx = Int32(block_offset)
            _stage_q_u32_block(
                q_u32,
                q_idx,
                head_tile_start,
                group_idx * Int32(_MLA_NOPE_GROUP_Q_U32),
                Int32(_MLA_NOPE_GROUP_Q_VECS),
                Int32(_MLA_NOPE_GROUP_Q_VECS),
                scratch_q_addr,
                lane,
            )
            _stage_kv_bf16_block(
                kv_rows_u32,
                sTokenIdx,
                sScale,
                Int32(_MLA_NOPE_U32_OFFSET) + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
                Int32(_MLA_NOPE_GROUP_KV_BF16_VECS),
                Int32(_MLA_NOPE_GROUP_KV_BF16_VECS),
                scratch_k_addr,
                num_kv,
                lane,
            )
            cute.arch.sync_threads()
            frag_tmp = cute.make_rmem_tensor(frag_layout, Float32)
            _zero_score_frag(frag_tmp)
            _literal_qk_mma_into_sfrag_bf16(
                frag_tmp,
                scratch_q_addr,
                scratch_k_addr,
                lane,
                Int32(0),
                Int32(1),
                Int32(1),
                Int32(_MLA_NOPE_QK_NUM_MMA_D),
                Int32(_MLA_NOPE_GROUP_Q_VECS),
                Int32(_MLA_NOPE_GROUP_KV_BF16_VECS),
            )
            for reg_id in cutlass.range_constexpr(8):
                score_frag[0, 0, reg_id] = Float32(
                    score_frag[0, 0, reg_id] + frag_tmp[0, 0, reg_id] * Float32(1.0e-30)
                )
            cute.arch.sync_threads()

    for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
        for reg_id in cutlass.range_constexpr(8):
            row_slot = (reg_id % 4) // 2
            head_local = lane_group + Int32(8) * row_slot
            head_idx = head_tile_start + head_local
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            token_idx = Int32(sTokenIdx[token_local])
            valid = token_local < tile_tokens
            if valid:
                # Default to the legacy 3cf DSv4 contract. The b23 finite
                # zero-score sentinel policy is retained as an explicit opt-in.
                if cutlass.const_expr(
                    os.environ.get(_ENV_ACTIVE_SENTINEL_ZERO, "0").strip().lower()
                    not in _ENV_TRUE_VALUES
                ):
                    valid = valid and token_idx >= Int32(0)
            if valid:
                valid = valid and token_idx < num_kv
            if valid:
                valid = valid and head_idx < num_heads
            score_frag[0, mma_kv, reg_id] = (
                Float32(score_frag[0, mma_kv, reg_id] * sm_scale_log2)
                if valid
                else Float32(-Float32.inf)
            )
    cute.arch.sync_threads()



@cute.jit
def _pipeline_stage_kv_async(
    kv_rows_u32: cute.Tensor,
    kv_scales: cute.Tensor,
    page_table_1: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    kv_nope_base_addr: Int32,
    kv_rope_base_addr: Int32,
    q_idx: Int32,
    token_base: Int32,
    token_end: Int32,
    num_kv: Int32,
    lane: Int32,
):
    """Stage token indices, scales, and K/V into smem for one tile (async, no Q staging)."""
    _stage_token_indices(page_table_1, sTokenIdx, q_idx, token_base, token_end, lane)
    cute.arch.sync_threads()
    _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _stage_kv_u32_block_async(
            kv_rows_u32,
            sTokenIdx,
            Int32(_MLA_NOPE_U32_OFFSET) + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
            Int32(_MLA_NOPE_GROUP_KV_VECS),
            Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
            kv_nope_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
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
        kv_rope_base_addr,
        num_kv,
        lane,
    )
    cute.arch.cp_async_commit_group()



@cute.jit
def _pipeline_stage_q_async(
    q_u32: cute.Tensor,
    q_base_addr: Int32,
    q_idx: Int32,
    head_tile_start: Int32,
    lane: Int32,
):
    """Stage Q into smem (async). Call AFTER QK compute frees q_stage."""
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _stage_q_u32_block_async(
            q_u32,
            q_idx,
            head_tile_start,
            group_idx * Int32(_MLA_NOPE_GROUP_Q_U32),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            q_base_addr + group_idx * Int32(_MLA_Q_NOPE_STAGE_BYTES),
            lane,
        )
    _stage_q_u32_block_async(
        q_u32,
        q_idx,
        head_tile_start,
        Int32(_MLA_NOPE_DIM // 2),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
        q_base_addr + Int32(_MLA_SCALE_GROUPS * _MLA_Q_NOPE_STAGE_BYTES),
        lane,
    )
    cute.arch.cp_async_commit_group()


@cute.jit
def _pipeline_stage_tile_async(
    q_u32: cute.Tensor,
    kv_rows_u32: cute.Tensor,
    kv_scales: cute.Tensor,
    page_table_1: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    q_base_addr: Int32,
    kv_nope_base_addr: Int32,
    kv_rope_base_addr: Int32,
    q_idx: Int32,
    head_tile_start: Int32,
    token_base: Int32,
    token_end: Int32,
    num_kv: Int32,
    lane: Int32,
):
    """Stage token indices, scales, Q, and K/V into smem for one tile (async)."""
    tile_tokens = token_end - token_base
    _stage_token_indices(page_table_1, sTokenIdx, q_idx, token_base, token_end, lane)
    cute.arch.sync_threads()
    _stage_all_token_scales(kv_scales, sTokenIdx, sScale, num_kv, lane)
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _stage_q_u32_block_async(
            q_u32,
            q_idx,
            head_tile_start,
            group_idx * Int32(_MLA_NOPE_GROUP_Q_U32),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            q_base_addr + group_idx * Int32(_MLA_Q_NOPE_STAGE_BYTES),
            lane,
        )
    _stage_q_u32_block_async(
        q_u32,
        q_idx,
        head_tile_start,
        Int32(_MLA_NOPE_DIM // 2),
        Int32(_MLA_ROPE_VECS),
        Int32(_MLA_ROPE_VECS),
        q_base_addr + Int32(_MLA_SCALE_GROUPS * _MLA_Q_NOPE_STAGE_BYTES),
        lane,
    )
    cute.arch.cp_async_commit_group()
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _stage_kv_u32_block_async(
            kv_rows_u32,
            sTokenIdx,
            Int32(_MLA_NOPE_U32_OFFSET) + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
            Int32(_MLA_NOPE_GROUP_KV_VECS),
            Int32(_MLA_KV_NOPE_QK_STRIDE_128B),
            kv_nope_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES),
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
        kv_rope_base_addr,
        num_kv,
        lane,
    )
    cute.arch.cp_async_commit_group()



@cute.jit
def _qk_compute_from_staged_data(
    score_frag: cute.Tensor,
    q_base_addr: Int32,
    kv_nope_base_addr: Int32,
    kv_rope_base_addr: Int32,
    sScale: cute.Tensor,
    sTokenIdx: cute.Tensor,
    head_tile_start: Int32,
    tile_tokens: Int32,
    sm_scale_log2: Float32,
    num_heads: Int32,
    num_kv: Int32,
    lane: Int32,
):
    """QK compute from staged Q+K smem data. Assumes cp.async wait already done."""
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
            head_local = lane_group + Int32(8) * row_slot
            head_idx = head_tile_start + head_local
            token_local = (
                mma_kv * 16
                + lane_pair_base
                + Int32(8) * (reg_id // 4)
                + Int32(reg_id % 2)
            )
            token_idx = Int32(sTokenIdx[token_local])
            valid = token_local < tile_tokens
            if valid:
                # Default to the legacy 3cf DSv4 contract. The b23 finite
                # zero-score sentinel policy is retained as an explicit opt-in.
                if cutlass.const_expr(
                    os.environ.get(_ENV_ACTIVE_SENTINEL_ZERO, "0").strip().lower()
                    not in _ENV_TRUE_VALUES
                ):
                    valid = valid and token_idx >= Int32(0)
            if valid:
                valid = valid and token_idx < num_kv
            if valid:
                valid = valid and head_idx < num_heads
            score_frag[0, mma_kv, reg_id] = (
                Float32(score_frag[0, mma_kv, reg_id] * sm_scale_log2)
                if valid
                else Float32(-Float32.inf)
            )
    cute.arch.sync_threads()


@cute.jit
def _run_extra_bf16_n16_qk_cost_from_staged_q(
    kv_rows_u32: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    q_base_addr: Int32,
    kv_base_addr: Int32,
    num_kv: Int32,
    lane: Int32,
    o_frag0: cute.Tensor,
):
    frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        _stage_kv_bf16_block(
            kv_rows_u32,
            sTokenIdx,
            sScale,
            Int32(_MLA_NOPE_U32_OFFSET) + group_idx * Int32(_MLA_NOPE_GROUP_KV_U32),
            Int32(_MLA_NOPE_GROUP_KV_BF16_VECS),
            Int32(_MLA_NOPE_GROUP_KV_BF16_VECS),
            kv_base_addr,
            num_kv,
            lane,
        )
        cute.arch.sync_threads()

        frag_tmp = cute.make_rmem_tensor(frag_layout, Float32)
        _zero_score_frag(frag_tmp)
        _literal_qk_mma_into_sfrag_bf16(
            frag_tmp,
            q_base_addr + group_idx * Int32(_MLA_Q_NOPE_STAGE_BYTES),
            kv_base_addr,
            lane,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(_MLA_NOPE_QK_NUM_MMA_D),
            Int32(_MLA_NOPE_GROUP_Q_VECS),
            Int32(_MLA_NOPE_GROUP_KV_BF16_VECS),
        )
        for reg_id in cutlass.range_constexpr(8):
            o_frag0[0, 0, reg_id] = Float32(
                o_frag0[0, 0, reg_id] + frag_tmp[0, 0, reg_id] * Float32(1.0e-30)
            )
        cute.arch.sync_threads()



@cute.jit
def _accumulate_pv_groups_from_p_frag_staged(
    o_frag0: cute.Tensor,
    o_frag1: cute.Tensor,
    o_frag2: cute.Tensor,
    o_frag3: cute.Tensor,
    o_frag4: cute.Tensor,
    o_frag5: cute.Tensor,
    o_frag6: cute.Tensor,
    p_frag: cute.Tensor,
    sScale: cute.Tensor,
    kv_nope_base_addr: Int32,
    lane: Int32,
):
    for block_offset in cutlass.range_constexpr(_MLA_SCALE_GROUPS):
        group_idx = Int32(block_offset)
        scale_base = group_idx * Int32(_MLA_TOKEN_TILE)
        tile_output_scale = _warp_allreduce_max(Float32(sScale[scale_base + lane]))
        tile_pv_scale = (
            Float32(0.0)
            if tile_output_scale == Float32(0.0)
            else cute.arch.rcp_approx(tile_output_scale)
        )
        group_base_addr = kv_nope_base_addr + group_idx * Int32(_MLA_KV_NOPE_QK_GROUP_BYTES)
        if cutlass.const_expr(block_offset == 0):
            _run_staged_pv_group_into_target(
                o_frag0, p_frag, sScale, group_base_addr, scale_base, tile_pv_scale,
                Int32(_MLA_KV_NOPE_QK_STRIDE_128B), lane
            )
        elif cutlass.const_expr(block_offset == 1):
            _run_staged_pv_group_into_target(
                o_frag1, p_frag, sScale, group_base_addr, scale_base, tile_pv_scale,
                Int32(_MLA_KV_NOPE_QK_STRIDE_128B), lane
            )
        elif cutlass.const_expr(block_offset == 2):
            _run_staged_pv_group_into_target(
                o_frag2, p_frag, sScale, group_base_addr, scale_base, tile_pv_scale,
                Int32(_MLA_KV_NOPE_QK_STRIDE_128B), lane
            )
        elif cutlass.const_expr(block_offset == 3):
            _run_staged_pv_group_into_target(
                o_frag3, p_frag, sScale, group_base_addr, scale_base, tile_pv_scale,
                Int32(_MLA_KV_NOPE_QK_STRIDE_128B), lane
            )
        elif cutlass.const_expr(block_offset == 4):
            _run_staged_pv_group_into_target(
                o_frag4, p_frag, sScale, group_base_addr, scale_base, tile_pv_scale,
                Int32(_MLA_KV_NOPE_QK_STRIDE_128B), lane
            )
        elif cutlass.const_expr(block_offset == 5):
            _run_staged_pv_group_into_target(
                o_frag5, p_frag, sScale, group_base_addr, scale_base, tile_pv_scale,
                Int32(_MLA_KV_NOPE_QK_STRIDE_128B), lane
            )
        else:
            _run_staged_pv_group_into_target(
                o_frag6, p_frag, sScale, group_base_addr, scale_base, tile_pv_scale,
                Int32(_MLA_KV_NOPE_QK_STRIDE_128B), lane
            )


@cute.jit
def _store_output_groups(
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
    out_row_idx: Int32,
    head_tile_start: Int32,
    lane: Int32,
):
    _store_output_group(
        out_tensor,
        o_frag0,
        d_frag,
        out_row_idx,
        head_tile_start,
        Int32(0),
        lane,
    )
    _store_output_group(
        out_tensor,
        o_frag1,
        d_frag,
        out_row_idx,
        head_tile_start,
        Int32(1),
        lane,
    )
    _store_output_group(
        out_tensor,
        o_frag2,
        d_frag,
        out_row_idx,
        head_tile_start,
        Int32(2),
        lane,
    )
    _store_output_group(
        out_tensor,
        o_frag3,
        d_frag,
        out_row_idx,
        head_tile_start,
        Int32(3),
        lane,
    )
    _store_output_group(
        out_tensor,
        o_frag4,
        d_frag,
        out_row_idx,
        head_tile_start,
        Int32(4),
        lane,
    )
    _store_output_group(
        out_tensor,
        o_frag5,
        d_frag,
        out_row_idx,
        head_tile_start,
        Int32(5),
        lane,
    )
    _store_output_group(
        out_tensor,
        o_frag6,
        d_frag,
        out_row_idx,
        head_tile_start,
        Int32(6),
        lane,
    )
    _store_output_group(
        out_tensor,
        o_frag_rope,
        d_frag,
        out_row_idx,
        head_tile_start,
        Int32(7),
        lane,
    )


@cute.jit
def _store_output_groups_chunked(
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
    out_row_idx: Int32,
    out_chunk_idx: Int32,
    head_tile_start: Int32,
    lane: Int32,
):
    _store_output_group_chunked(
        out_tensor,
        o_frag0,
        d_frag,
        out_row_idx,
        out_chunk_idx,
        head_tile_start,
        Int32(0),
        lane,
    )
    _store_output_group_chunked(
        out_tensor,
        o_frag1,
        d_frag,
        out_row_idx,
        out_chunk_idx,
        head_tile_start,
        Int32(1),
        lane,
    )
    _store_output_group_chunked(
        out_tensor,
        o_frag2,
        d_frag,
        out_row_idx,
        out_chunk_idx,
        head_tile_start,
        Int32(2),
        lane,
    )
    _store_output_group_chunked(
        out_tensor,
        o_frag3,
        d_frag,
        out_row_idx,
        out_chunk_idx,
        head_tile_start,
        Int32(3),
        lane,
    )
    _store_output_group_chunked(
        out_tensor,
        o_frag4,
        d_frag,
        out_row_idx,
        out_chunk_idx,
        head_tile_start,
        Int32(4),
        lane,
    )
    _store_output_group_chunked(
        out_tensor,
        o_frag5,
        d_frag,
        out_row_idx,
        out_chunk_idx,
        head_tile_start,
        Int32(5),
        lane,
    )
    _store_output_group_chunked(
        out_tensor,
        o_frag6,
        d_frag,
        out_row_idx,
        out_chunk_idx,
        head_tile_start,
        Int32(6),
        lane,
    )
    _store_output_group_chunked(
        out_tensor,
        o_frag_rope,
        d_frag,
        out_row_idx,
        out_chunk_idx,
        head_tile_start,
        Int32(7),
        lane,
    )


@cute.jit
def _run_one_pass_sparse_mla_tile(
    q_u32: cute.Tensor,
    kv_rows_u32: cute.Tensor,
    kv_scales: cute.Tensor,
    page_table_1: cute.Tensor,
    sTokenIdx: cute.Tensor,
    sScale: cute.Tensor,
    q_base_addr: Int32,
    kv_base_addr: Int32,
    q_idx: Int32,
    head_tile_start: Int32,
    token_start: Int32,
    token_end: Int32,
    sm_scale_log2: Float32,
    qk_bf16: bool,
    extra_bf16_n16_cost: bool,
    lane: Int32,
    out_tensor: cute.Tensor,
    out_row_idx: Int32,
    out_chunk_idx: Int32,
    lse_tensor: cute.Tensor | None,
):
    md_layout = cute.make_layout((1, 2), stride=(2, 1))
    frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
    p_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 4), stride=(8, 4, 1))
    o_layout = cute.make_layout((1, _MLA_VO_NUM_MMA_D, 8), stride=(_MLA_VO_NUM_MMA_D * 8, 8, 1))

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
    _zero_output_frag(o_frag0)
    _zero_output_frag(o_frag1)
    _zero_output_frag(o_frag2)
    _zero_output_frag(o_frag3)
    _zero_output_frag(o_frag4)
    _zero_output_frag(o_frag5)
    _zero_output_frag(o_frag6)
    _zero_output_frag(o_frag_rope)
    if token_end - token_start <= Int32(_MLA_TOKEN_TILE):
        # Single-tile path: already single-pass, unchanged
        score_frag = cute.make_rmem_tensor(frag_layout, Float32)
        if cutlass.const_expr(
            qk_bf16 or os.environ.get("B12X_MLA_DEBUG_QK_BF16", "0") == "1"
        ):
            _compute_score_tile_scaled(
                score_frag,
                q_u32,
                kv_rows_u32,
                kv_scales,
                page_table_1,
                sTokenIdx,
                sScale,
                q_base_addr,
                kv_base_addr,
                q_idx,
                head_tile_start,
                token_start,
                token_end,
                sm_scale_log2,
                lane,
                True,
            )
            num_kv = _page_major_num_tokens(kv_rows_u32)
            _pipeline_stage_kv_async(
                kv_rows_u32,
                kv_scales,
                page_table_1,
                sTokenIdx,
                sScale,
                kv_base_addr,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                q_idx,
                token_start,
                token_end,
                num_kv,
                lane,
            )
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        else:
            _compute_score_tile_scaled_from_staged_nope(
                score_frag,
                q_u32,
                kv_rows_u32,
                kv_scales,
                page_table_1,
                sTokenIdx,
                sScale,
                q_base_addr,
                kv_base_addr,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                q_idx,
                head_tile_start,
                token_start,
                token_end,
                sm_scale_log2,
                lane,
                extra_bf16_n16_cost,
            )
        _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)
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
    else:
        # Multi-tile: serial K/V staging (single buffer, saves ~21KB smem for 2x occupancy)
        num_heads = Int32(q_u32.shape[1])
        num_kv = _page_major_num_tokens(kv_rows_u32)

        # Prologue: stage Q into smem once (Q is the same for all tiles)
        _pipeline_stage_q_async(
            q_u32, q_base_addr, q_idx, head_tile_start, lane,
        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        token_base = token_start

        while token_base < token_end:
            tile_end = cutlass.select_(
                token_base + Int32(_MLA_TOKEN_TILE) < token_end,
                token_base + Int32(_MLA_TOKEN_TILE),
                token_end,
            )

            score_frag = cute.make_rmem_tensor(frag_layout, Float32)
            if cutlass.const_expr(
                qk_bf16 or os.environ.get("B12X_MLA_DEBUG_QK_BF16", "0") == "1"
            ):
                _compute_score_tile_scaled(
                    score_frag,
                    q_u32,
                    kv_rows_u32,
                    kv_scales,
                    page_table_1,
                    sTokenIdx,
                    sScale,
                    q_base_addr,
                    kv_base_addr,
                    q_idx,
                    head_tile_start,
                    token_base,
                    tile_end,
                    sm_scale_log2,
                    lane,
                    True,
                )
            else:
                # Stage K/V for this tile into kv_stage_a
                _pipeline_stage_kv_async(
                    kv_rows_u32, kv_scales, page_table_1,
                    sTokenIdx, sScale,
                    kv_base_addr,
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    q_idx, token_base, tile_end, num_kv, lane,
                )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                # Compute QK on current tile (reads q_stage + kv_stage_a)
                _qk_compute_from_staged_data(
                    score_frag,
                    q_base_addr,
                    kv_base_addr,
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    sScale,
                    sTokenIdx,
                    head_tile_start,
                    tile_end - token_base,
                    sm_scale_log2,
                    num_heads,
                    num_kv,
                    lane,
                )

            # Softmax + O rescale + P norm + PV
            _update_softmax_stats_b2(score_frag, m_frag, d_frag, o_rescale_frag)

            # Rescale O accumulator: O *= exp2(m_prev - m_new) for each row_slot
            for row_slot in cutlass.range_constexpr(2):
                rs = Float32(o_rescale_frag[0, row_slot])
                for mma_d in cutlass.range_constexpr(_MLA_VO_NUM_MMA_D):
                    reg_base = row_slot * 2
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

            p_frag = cute.make_rmem_tensor(p_layout, Uint32)
            _fill_normalized_p_frag_from_scores(p_frag, score_frag, m_frag, d_frag)
            if cutlass.const_expr(
                qk_bf16 or os.environ.get("B12X_MLA_DEBUG_QK_BF16", "0") == "1"
            ):
                _pipeline_stage_kv_async(
                    kv_rows_u32, kv_scales, page_table_1,
                    sTokenIdx, sScale,
                    kv_base_addr,
                    kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                    q_idx, token_base, tile_end, num_kv, lane,
                )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
            _accumulate_pv_groups_from_p_frag_staged(
                o_frag0, o_frag1, o_frag2, o_frag3, o_frag4, o_frag5, o_frag6,
                p_frag, sScale, kv_base_addr, lane,
            )
            _literal_pv_mma_into_ofrag_bf16(
                o_frag_rope,
                p_frag,
                kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
                Int32(_MLA_ROPE_VECS),
                lane,
            )
            if cutlass.const_expr(
                extra_bf16_n16_cost
                and not qk_bf16
                and os.environ.get("B12X_MLA_DEBUG_QK_BF16", "0") != "1"
            ):
                _run_extra_bf16_n16_qk_cost_from_staged_q(
                    kv_rows_u32,
                    sTokenIdx,
                    sScale,
                    q_base_addr,
                    kv_base_addr,
                    num_kv,
                    lane,
                    o_frag0,
                )

            token_base = tile_end
    _store_output_groups(
        out_tensor,
        o_frag0,
        o_frag1,
        o_frag2,
        o_frag3,
        o_frag4,
        o_frag5,
        o_frag6,
        o_frag_rope,
        d_frag,
        out_row_idx,
        head_tile_start,
        lane,
    )
    if cutlass.const_expr(lse_tensor is not None):
        _store_partial_lse(
            lse_tensor,
            out_row_idx,
            head_tile_start,
            m_frag,
            d_frag,
            lane,
        )

def get_sparse_mla_shared_storage_cls():
    class SharedStorage:
        pass

    SharedStorage.__annotations__ = {
        "q_stage": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, int(_MLA_Q_STAGE_BYTES)],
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
        "token_scale_a": cute.struct.Align[
            cute.struct.MemRange[cutlass.Float32, _MLA_SCALE_STAGE_ELEMS],
            16,
        ],
    }
    return cute.struct(SharedStorage)


class SparseMLAKernel:
    """Single-pass sparse MLA kernel using MXFP8 MMA for nope and BF16 MMA for rope."""

    def __init__(self, head_tiles: int, *, qk_bf16: bool = False, extra_bf16_n16_cost: bool = False):
        self.head_tiles = int(head_tiles)
        self.qk_bf16 = bool(qk_bf16)
        self.extra_bf16_n16_cost = bool(extra_bf16_n16_cost)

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
            grid=(output.shape[0], self.head_tiles, 1),
            block=[_MLA_WARP_THREADS, 1, 1],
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
        lane = cute.arch.lane_idx()
        q_idx, head_tile_idx, _ = cute.arch.block_idx()
        q_idx = Int32(q_idx)
        head_tile_start = Int32(head_tile_idx * _MLA_HEADS_PER_TILE)
        token_end = _clamp_active_token_count(active_token_counts, q_idx, Int32(page_table_1.shape[1]))

        if token_end <= Int32(0):
            _store_inert_output_tile(output, lse_output, q_idx, head_tile_start, lane)
        else:
            smem = cutlass.utils.SmemAllocator()
            SharedStorage = get_sparse_mla_shared_storage_cls()
            storage = smem.allocate(SharedStorage)
            sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
            sScale = storage.token_scale_a.get_tensor(
                cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,)))
            q_base_addr = shared_ptr_to_u32(storage.q_stage.data_ptr())
            kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())

            _run_one_pass_sparse_mla_tile(
                q_u32,
                kv_rows_u32,
                kv_scales,
                page_table_1,
                sTokenIdx,
                sScale,
                q_base_addr,
                kv_base_addr,
                q_idx,
                head_tile_start,
                Int32(0),
                token_end,
                Float32(_DSV4_DEFAULT_SM_SCALE_LOG2),
                self.qk_bf16,
                self.extra_bf16_n16_cost,
                lane,
                output,
                q_idx,
                Int32(0),
                lse_output,
            )


class DSv4PageMajorLoaderProbe:
    """Test-only kernel for validating DSv4 page-major KV load offsets."""

    @cute.jit
    def __call__(
        self,
        kv_pages_u32: cute.Tensor,
        token_ids: cute.Tensor,
        nope_u32_out: cute.Tensor,
        scale_out: cute.Tensor,
        rope_u32_out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            kv_pages_u32,
            token_ids,
            nope_u32_out,
            scale_out,
            rope_u32_out,
        ).launch(
            grid=(token_ids.shape[0], 1, 1),
            block=[_MLA_WARP_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        kv_pages_u32: cute.Tensor,
        token_ids: cute.Tensor,
        nope_u32_out: cute.Tensor,
        scale_out: cute.Tensor,
        rope_u32_out: cute.Tensor,
    ):
        lane = cute.arch.lane_idx()
        row_idx, _, _ = cute.arch.block_idx()
        row_idx = Int32(row_idx)
        token_idx = Int32(token_ids[row_idx])
        page_block = _page_major_page_block(kv_pages_u32)
        num_kv = _page_major_num_tokens(kv_pages_u32)
        if token_idx >= Int32(0) and token_idx < num_kv:
            page_idx, nope_token_u32 = _page_major_token_u32_offset(
                token_idx,
                page_block,
                Int32(_MLA_NOPE_U32_OFFSET),
            )
            _, rope_token_u32 = _page_major_token_u32_offset(
                token_idx,
                page_block,
                Int32(_MLA_ROPE_U32_OFFSET),
            )
            if lane < Int32(16):
                nope_u32_out[row_idx, lane] = Uint32(kv_pages_u32[page_idx, nope_token_u32 + lane])
            if lane < Int32(_MLA_SCALE_GROUPS):
                scale_out[row_idx, lane] = _page_major_load_scale(
                    kv_pages_u32,
                    token_idx,
                    lane,
                    page_block,
                )
            if lane < Int32(8):
                rope_u32_out[row_idx, lane] = Uint32(kv_pages_u32[page_idx, rope_token_u32 + lane])


class DSv4QKScoreProbe:
    """Test-only kernel that stops after the first QK score tile."""

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        kv_pages_u32: cute.Tensor,
        page_table_1: cute.Tensor,
        active_token_counts: cute.Tensor,
        sm_scale: cute.Tensor,
        score_out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_u32,
            kv_pages_u32,
            page_table_1,
            active_token_counts,
            sm_scale,
            score_out,
        ).launch(
            grid=(1, 1, 1),
            block=[_MLA_WARP_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        kv_pages_u32: cute.Tensor,
        page_table_1: cute.Tensor,
        active_token_counts: cute.Tensor,
        sm_scale: cute.Tensor,
        score_out: cute.Tensor,
    ):
        lane = cute.arch.lane_idx()
        token_end = _clamp_active_token_count(active_token_counts, Int32(0), Int32(page_table_1.shape[1]))
        smem = cutlass.utils.SmemAllocator()
        SharedStorage = get_sparse_mla_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        sTokenIdx = storage.token_idx.get_tensor(cute.make_layout((_MLA_TOKEN_TILE,), stride=(1,)))
        sScale = storage.token_scale_a.get_tensor(
            cute.make_layout((_MLA_SCALE_STAGE_ELEMS,), stride=(1,))
        )
        q_base_addr = shared_ptr_to_u32(storage.q_stage.data_ptr())
        kv_base_addr = shared_ptr_to_u32(storage.kv_stage_a.data_ptr())
        frag_layout = cute.make_layout((1, _MLA_NUM_MMA_KV, 8), stride=(16, 8, 1))
        score_frag = cute.make_rmem_tensor(frag_layout, Float32)
        # TODO(Track I): this probe currently exposes NaNs before softmax/PV,
        # so the next fix belongs in the staged QK MMA path below, not in the
        # page-major byte loader.  See
        # test_dsv4_qk_score_probe_is_finite_before_softmax.
        _compute_score_tile_scaled_from_staged_nope(
            score_frag,
            q_u32,
            kv_pages_u32,
            kv_pages_u32,
            page_table_1,
            sTokenIdx,
            sScale,
            q_base_addr,
            kv_base_addr,
            kv_base_addr + Int32(_MLA_KV_NOPE_QK_STAGE_BYTES),
            Int32(0),
            Int32(0),
            Int32(0),
            token_end,
            Float32(sm_scale[Int32(0)] * attention_utils.LOG2_E),
            lane,
            False,
        )
        for mma_kv in cutlass.range_constexpr(_MLA_NUM_MMA_KV):
            for reg_id in cutlass.range_constexpr(8):
                score_out[lane, mma_kv * 8 + reg_id] = Float32(
                    score_frag[0, mma_kv, reg_id]
                )


@lru_cache(maxsize=32)
def _build_sparse_mla_kernel_for_shape(
    traits: SparseMLATraits,
    head_tiles: int,
    active_sentinel_zero_policy: int,
    qk_bf16_policy: int,
    extra_bf16_n16_cost_policy: int,
) -> SparseMLAKernel:
    del traits, active_sentinel_zero_policy
    return SparseMLAKernel(
        head_tiles,
        qk_bf16=bool(qk_bf16_policy),
        extra_bf16_n16_cost=bool(extra_bf16_n16_cost_policy),
    )


@lru_cache(maxsize=1)
def _build_page_major_loader_probe() -> DSv4PageMajorLoaderProbe:
    return DSv4PageMajorLoaderProbe()


@lru_cache(maxsize=2)
def _build_qk_score_probe(active_sentinel_zero_policy: int) -> DSv4QKScoreProbe:
    del active_sentinel_zero_policy
    return DSv4QKScoreProbe()


def clear_sparse_mla_kernel_cache() -> None:
    _build_sparse_mla_kernel_for_shape.cache_clear()
    _build_page_major_loader_probe.cache_clear()
    _build_qk_score_probe.cache_clear()


def _view_last_dim_as_u32(tensor: torch.Tensor) -> torch.Tensor:
    byte_width = tensor.shape[-1] * tensor.element_size()
    if byte_width % 4 != 0:
        raise ValueError(f"last dimension byte-width must be divisible by 4, got {byte_width}")
    if tensor.dtype == torch.uint8 and tensor.stride(-1) == 1:
        if tensor.storage_offset() % 4 != 0:
            raise ValueError(f"uint8 view storage offset must be 4-byte aligned, got {tensor.storage_offset()}")
        if any(stride % 4 != 0 for stride in tensor.stride()[:-1]):
            raise ValueError(f"uint8 view non-last strides must be 4-byte aligned, got {tuple(tensor.stride())}")
        return tensor.view(torch.uint32)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    byte_view = tensor.view(torch.uint8).reshape(*tensor.shape[:-1], byte_width)
    return byte_view.view(torch.uint32).reshape(*tensor.shape[:-1], byte_width // 4)


def run_page_major_loader_probe(
    *,
    kv_cache: torch.Tensor,
    token_ids: torch.Tensor,
    nope_u32_out: torch.Tensor,
    scale_out: torch.Tensor,
    rope_u32_out: torch.Tensor,
) -> None:
    """Copy selected DSv4 KV fields through the same page-major loader math as the kernel."""
    if token_ids.dtype != torch.int32 or token_ids.ndim != 1:
        raise ValueError(f"token_ids must be rank-1 int32, got {tuple(token_ids.shape)} {token_ids.dtype}")
    if token_ids.device != kv_cache.device:
        raise ValueError("token_ids must be on the same device as kv_cache")
    if nope_u32_out.shape != (token_ids.shape[0], 16) or nope_u32_out.dtype != torch.uint32:
        raise ValueError("nope_u32_out must be uint32[token_count, 16]")
    if scale_out.shape != (token_ids.shape[0], _MLA_SCALE_GROUPS) or scale_out.dtype != torch.float32:
        raise ValueError(f"scale_out must be float32[token_count, {_MLA_SCALE_GROUPS}]")
    if rope_u32_out.shape != (token_ids.shape[0], 8) or rope_u32_out.dtype != torch.uint32:
        raise ValueError("rope_u32_out must be uint32[token_count, 8]")
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    kernel = _build_page_major_loader_probe()
    args = (
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(token_ids, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(nope_u32_out, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(scale_out, cutlass.Float32, assumed_align=4),
        _to_kernel_tensor(rope_u32_out, cutlass.Uint32, assumed_align=16),
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(token_ids),
        _tensor_meta_key(nope_u32_out),
        _tensor_meta_key(scale_out),
        _tensor_meta_key(rope_u32_out),
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def run_qk_score_probe(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    score_out: torch.Tensor,
) -> None:
    """Run the first DSv4 QK tile and expose raw score fragments for diagnostics."""
    if q_all.ndim != 3 or q_all.dtype != torch.bfloat16:
        raise ValueError(f"q_all must be bf16[rows, heads, 512], got {tuple(q_all.shape)} {q_all.dtype}")
    if page_table_1.dtype != torch.int32 or page_table_1.ndim != 2:
        raise ValueError("page_table_1 must be int32[rows, width]")
    if active_token_counts.dtype != torch.int32 or active_token_counts.shape != (q_all.shape[0],):
        raise ValueError("active_token_counts must be int32[rows]")
    if score_out.shape != (_MLA_WARP_THREADS, _MLA_NUM_MMA_KV * 8) or score_out.dtype != torch.float32:
        raise ValueError(f"score_out must be float32[{_MLA_WARP_THREADS}, {_MLA_NUM_MMA_KV * 8}]")
    q_u32 = _view_last_dim_as_u32(q_all)
    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    if isinstance(sm_scale, torch.Tensor):
        sm_scale_tensor = sm_scale
    else:
        sm_scale_tensor = torch.tensor([sm_scale], dtype=torch.float32, device=q_all.device)
    active_sentinel_zero_policy = _active_sentinel_zero_policy_key()
    kernel = _build_qk_score_probe(active_sentinel_zero_policy)
    args = (
        _to_kernel_tensor(q_u32, cutlass.Uint32, assumed_align=16),
        _to_kernel_tensor(kv_pages_u32, cutlass.Uint32, assumed_align=16, mark_dynamic=False),
        _to_kernel_tensor(page_table_1, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(active_token_counts, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(sm_scale_tensor, cutlass.Float32, assumed_align=4),
        _to_kernel_tensor(score_out, cutlass.Float32, assumed_align=16),
        current_cuda_stream(),
    )
    cache_key = (
        _tensor_meta_key(q_u32),
        _tensor_meta_key(kv_pages_u32),
        _tensor_meta_key(page_table_1),
        _tensor_meta_key(active_token_counts),
        _tensor_meta_key(score_out),
        (_ENV_ACTIVE_SENTINEL_ZERO, active_sentinel_zero_policy),
    )
    _run_cached_host_launcher(kernel, cache_key, args)


def supports_sparse_mla_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    v_head_dim: int,
) -> bool:
    # Keep the DSv4 kernel opt-in until parity tests cover the full production
    # contract.  Do not use the old B12X_MLA_DSV4_UNSAFE_KERNEL escape hatch.
    if os.environ.get("B12X_MLA_DSV4_ENABLE_KERNEL", "0") != "1":
        return False
    if os.environ.get("B12X_MLA_FORCE_REFERENCE", "0") == "1":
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


def run_sparse_mla_kernel(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    active_token_counts: torch.Tensor,
    sm_scale: float | torch.Tensor,
    output: torch.Tensor,
    lse_output: torch.Tensor | None = None,
    workspace: object | None = None,
    qk_bf16: bool = False,
) -> None:
    traits = select_sparse_mla_traits(
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        output_dtype=output.dtype,
        v_head_dim=output.shape[-1],
    )
    if traits is None:
        raise ValueError("sparse MLA kernel only supports the exact CUDA DSv4 contract")
    if active_token_counts.dtype != torch.int32:
        raise ValueError(
            f"active_token_counts must have dtype torch.int32, got {active_token_counts.dtype}"
        )
    if active_token_counts.device != q_all.device:
        raise ValueError("active_token_counts must be on the same device as q_all")
    if active_token_counts.ndim != 1 or active_token_counts.shape[0] != q_all.shape[0]:
        raise ValueError(
            "active_token_counts must be rank-1 with one entry per query row, "
            f"got {tuple(active_token_counts.shape)} for q rows {q_all.shape[0]}"
        )

    kv_pages_u32 = _extract_packed_kv_runtime_views(kv_cache)
    q_u32 = _view_last_dim_as_u32(q_all)
    if isinstance(sm_scale, torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("sm_scale tensor input is not graph-safe for the DSv4 constant-scale kernel")
        sm_scale_value = float(sm_scale.detach().cpu().reshape(-1)[0].item())
    else:
        sm_scale_value = float(sm_scale)
    if abs(sm_scale_value - _DSV4_DEFAULT_SM_SCALE) > 1e-6:
        raise ValueError(
            "sparse MLA DSv4 kernel is specialized for the default 512-dim "
            f"scale {_DSV4_DEFAULT_SM_SCALE}, got {sm_scale_value}"
        )
    if lse_output is not None:
        if lse_output.shape != (q_all.shape[0], output.shape[1]) or lse_output.dtype != torch.float32:
            raise ValueError(
                "lse_output must be float32[rows, heads], "
                f"got {tuple(lse_output.shape)} {lse_output.dtype}"
            )
        if lse_output.device != q_all.device:
            raise ValueError("lse_output must be on the same device as q_all")

    head_tiles = (int(output.shape[1]) + _MLA_HEADS_PER_TILE - 1) // _MLA_HEADS_PER_TILE
    active_sentinel_zero_policy = _active_sentinel_zero_policy_key()
    qk_bf16_policy = 1 if qk_bf16 else 0
    extra_bf16_n16_cost_policy = 0 if qk_bf16 else _extra_bf16_n16_cost_policy_key()
    kernel = _build_sparse_mla_kernel_for_shape(
        traits,
        head_tiles,
        active_sentinel_zero_policy,
        qk_bf16_policy,
        extra_bf16_n16_cost_policy,
    )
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
    # Use phantom tensors from workspace for stable cache keys when available.
    _cq = getattr(workspace, "_contract_q", None)
    _ckv, _cks = _workspace_contract_kv_tensors(workspace, kv_cache)
    _cpt = getattr(workspace, "_contract_page_table", None)
    _cnt = getattr(workspace, "_contract_nsa_cache_seqlens", None)
    _co = getattr(workspace, "_contract_output", None)
    _clse = getattr(workspace, "_contract_lse", None)
    cache_key = (
        _tensor_meta_key(_cq if _cq is not None else q_u32),
        _tensor_meta_key(_ckv if _ckv is not None else kv_pages_u32),
        _tensor_meta_key(_cks if _cks is not None else kv_pages_u32),
        _tensor_meta_key(_cpt if _cpt is not None else page_table_1),
        _tensor_meta_key(_cnt if _cnt is not None else active_token_counts),
        _tensor_meta_key(_co if _co is not None else output),
        None if lse_output is None else _tensor_meta_key(_clse if _clse is not None else lse_output),
        traits,
        head_tiles,
        str(output.dtype),
        (_ENV_ACTIVE_SENTINEL_ZERO, active_sentinel_zero_policy),
        ("qk_bf16", qk_bf16_policy),
        (_ENV_EXTRA_BF16_N16_COST, extra_bf16_n16_cost_policy),
    )
    _run_cached_host_launcher(kernel, cache_key, args)
