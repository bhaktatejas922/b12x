from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from b12x.attention.mla.reference_dsv4 import (
    _MLA_HEAD_DIM,
    _MLA_V_HEAD_DIM,
    pack_mla_kv_pages_reference,
    sparse_mla_reference,
)


DSV4_HEADS = 64
DSV4_HEAD_DIM = _MLA_HEAD_DIM
DSV4_V_HEAD_DIM = _MLA_V_HEAD_DIM
MAIN_PAGE_BLOCK = 256
MAIN_PHYSICAL_STRIDE = 149760
EXTRA_TIER_SPECS = {
    0: None,
    4: {"page_block": 64, "physical_stride": 37440, "width": 512},
    128: {"page_block": 2, "physical_stride": 1728, "width": 320},
}


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().reshape(-1),
        b.float().reshape(-1),
        dim=0,
    ).item()


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _with_page_padding(
    raw_pages: torch.Tensor,
    *,
    page_block: int,
    physical_stride: int,
) -> torch.Tensor:
    page_bytes = page_block * 584
    if raw_pages.ndim != 2 or raw_pages.shape[1] != page_bytes:
        raise ValueError(
            f"expected raw pages (*, {page_bytes}), got {tuple(raw_pages.shape)}"
        )
    storage = torch.empty(
        (raw_pages.shape[0], physical_stride),
        dtype=torch.uint8,
        device=raw_pages.device,
    )
    useful = torch.as_strided(
        storage,
        size=(raw_pages.shape[0], page_bytes),
        stride=(physical_stride, 1),
    )
    useful.copy_(raw_pages.view(torch.uint8))
    return torch.as_strided(
        storage,
        size=(raw_pages.shape[0], page_block, 1, 584),
        stride=(physical_stride, 584, 584, 1),
    )


def make_dsv4_rows4_case(
    *,
    rows: int,
    width: int = 128,
    compress_ratio: int = 0,
    seed: int = 1701,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    if compress_ratio not in EXTRA_TIER_SPECS:
        raise ValueError(f"unsupported compress_ratio={compress_ratio}")
    if device is None:
        device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)

    main_pages = max(2, _ceil_div(width, MAIN_PAGE_BLOCK) + 1)
    main_tokens = main_pages * MAIN_PAGE_BLOCK
    q = (
        torch.randn(
            rows,
            1,
            DSV4_HEADS,
            DSV4_HEAD_DIM,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.06
    )
    k_nope = (
        torch.randn(
            main_tokens,
            448,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.20
    )
    k_rope = (
        torch.randn(
            main_tokens,
            64,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.04
    )
    cache = _with_page_padding(
        pack_mla_kv_pages_reference(k_nope, k_rope, page_block=MAIN_PAGE_BLOCK),
        page_block=MAIN_PAGE_BLOCK,
        physical_stride=MAIN_PHYSICAL_STRIDE,
    )
    base = torch.arange(width, dtype=torch.int32, device=device)
    offsets = (torch.arange(rows, dtype=torch.int32, device=device) * 17).unsqueeze(1)
    indices = (base.unsqueeze(0) + offsets) % main_tokens
    active = torch.full((rows,), width, dtype=torch.int32, device=device)
    sink = torch.linspace(-0.4, 0.3, DSV4_HEADS, dtype=torch.float32, device=device)
    result = {
        "q": q,
        "cache": cache,
        "indices": indices.contiguous(),
        "active": active,
        "sink": sink,
    }

    spec = EXTRA_TIER_SPECS[compress_ratio]
    if spec is None:
        return result

    extra_width = int(spec["width"])
    extra_page_block = int(spec["page_block"])
    extra_physical_stride = int(spec["physical_stride"])
    extra_pages = max(2, _ceil_div(extra_width, extra_page_block) + 1)
    extra_tokens = extra_pages * extra_page_block
    extra_k_nope = (
        torch.randn(
            extra_tokens,
            448,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.20
    )
    extra_k_rope = (
        torch.randn(
            extra_tokens,
            64,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.04
    )
    extra_cache = _with_page_padding(
        pack_mla_kv_pages_reference(
            extra_k_nope,
            extra_k_rope,
            page_block=extra_page_block,
        ),
        page_block=extra_page_block,
        physical_stride=extra_physical_stride,
    )
    extra_base = torch.arange(extra_width, dtype=torch.int32, device=device)
    extra_offsets = (
        torch.arange(rows, dtype=torch.int32, device=device) * 31
    ).unsqueeze(1)
    extra_indices = (extra_base.unsqueeze(0) + extra_offsets) % extra_tokens
    extra_active = torch.full((rows,), extra_width, dtype=torch.int32, device=device)
    result.update(
        {
            "extra_cache": extra_cache,
            "extra_indices": extra_indices.contiguous(),
            "extra_active": extra_active,
        }
    )
    return result


def dsv4_reference_for_case(
    case: dict[str, torch.Tensor],
    *,
    rows: int | None = None,
    attn_sink: torch.Tensor | None | bool = True,
    cache_case: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if rows is None:
        rows = int(case["q"].shape[0])
    source = case if cache_case is None else cache_case
    sink = case["sink"] if attn_sink is True else attn_sink
    extra_cache = source.get("extra_cache")
    return sparse_mla_reference(
        q_all=case["q"][:rows, 0],
        kv_cache=source["cache"],
        page_table_1=case["indices"][:rows],
        active_token_counts=case["active"][:rows],
        extra_kv_cache=extra_cache,
        extra_page_table_1=None
        if extra_cache is None
        else case["extra_indices"][:rows],
        extra_active_token_counts=None
        if extra_cache is None
        else case["extra_active"][:rows],
        sm_scale=DSV4_HEAD_DIM**-0.5,
        v_head_dim=DSV4_V_HEAD_DIM,
        attn_sink=sink,
        return_lse=True,
    )


def assert_dsv4_close(
    *,
    actual: torch.Tensor,
    actual_lse: torch.Tensor,
    expected: torch.Tensor,
    expected_lse: torch.Tensor,
    min_cos: float = 0.999,
    max_lse_abs: float = 0.02,
) -> None:
    cos = cosine_similarity(actual, expected)
    lse_max_abs = float((actual_lse - expected_lse).abs().max().item())
    max_abs = float((actual - expected).abs().max().item())
    assert cos >= min_cos, f"cos={cos:.6f} max_abs={max_abs:.6f}"
    assert lse_max_abs <= max_lse_abs, (
        f"lse_max_abs={lse_max_abs:.6f} max_abs={max_abs:.6f} cos={cos:.6f}"
    )


def rows4_capacity(rows: int) -> int:
    return int(math.ceil(rows / 4) * 4)


def set_writable_torch_extensions_dir(monkeypatch) -> None:
    path = Path(os.environ.get("B12X_TEST_TORCH_EXTENSIONS_DIR", "/tmp/b12x_torch_extensions"))
    path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(path))


def skip_if_known_rows4_compile_failure(exc: BaseException) -> None:
    text = str(exc)
    if (
        "Unexpected instruction types specified for 'cvt'" in text
        or "NVPTX compiler invocation failed" in text
        or "Ptx assembly aborted" in text
    ):
        pytest.skip(
            "rows4 CuTe launcher did not compile in this CUDA/PTX toolchain"
        )
    raise exc


def case_to_sglang_indices(case: dict[str, torch.Tensor]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "swa_page_indices": case["indices"].unsqueeze(1).contiguous(),
        "swa_topk_lengths": case["active"].contiguous(),
        "extra_indices": None,
        "extra_topk_lengths": None,
    }
    if "extra_indices" in case:
        result["extra_indices"] = case["extra_indices"].unsqueeze(1).contiguous()
        result["extra_topk_lengths"] = case["extra_active"].contiguous()
    return result
