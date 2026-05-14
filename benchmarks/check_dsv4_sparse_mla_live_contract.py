#!/usr/bin/env python3
"""Check DSv4 sparse MLA compressed-tier sentinel policy.

SGLang can pass compressed-tier metadata with ``extra_topk_length == 1`` while
the active entry is ``-1``. The legacy DSv4 FlashMLA kernel stages zero K/V for
that sentinel and masks the lane. B12X can also opt into the b23 finite
zero-score policy with ``B12X_MLA_DSV4_ACTIVE_SENTINEL_ZERO=1`` while that
serving contract is being revalidated.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


sys.path.insert(0, str(_repo_root()))

from benchmarks.benchmark_dsv4_sparse_mla_main_only import (  # noqa: E402
    DSV4_V_REAL_DIM,
    _cosine,
    _make_case,
    _run_b12x,
    _run_v1,
)
from b12x.attention.mla.reference_dsv4 import _MLA_HEAD_DIM  # noqa: E402


def _parse_list(raw: str) -> list[str]:
    values = [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
    if not values:
        raise ValueError("expected at least one comma-separated value")
    return list(dict.fromkeys(values))


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def _active_sentinel_zero_policy() -> int:
    return int(
        os.environ.get("B12X_MLA_DSV4_ACTIVE_SENTINEL_ZERO", "0")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    )


def _apply_main_pattern(
    *,
    case: dict[str, torch.Tensor],
    pattern: str,
) -> None:
    active = case["active"]
    live_counts = torch.arange(
        2,
        2 + active.numel(),
        dtype=torch.int32,
        device=active.device,
    ).clamp(max=5)
    active.copy_(live_counts)

    if pattern == "default":
        return
    if pattern == "repeated_zero_active":
        indices = case["indices"]
        indices.fill_(-1)
        for row in range(int(indices.shape[0])):
            count = int(active[row].item())
            indices[row, :count] = 0
        return
    raise ValueError(f"unknown main pattern {pattern!r}")


def _apply_extra_pattern(
    *,
    case: dict[str, torch.Tensor],
    pattern: str,
) -> None:
    extra_indices = case.get("extra_indices")
    extra_active = case.get("extra_active")
    if extra_indices is None or extra_active is None:
        return

    extra_indices.fill_(-1)
    extra_active.fill_(1)
    if pattern == "all_invalid_active1":
        return
    if pattern == "all_invalid_active0":
        extra_active.fill_(0)
        return
    if pattern == "first_valid_all_rows":
        extra_indices[:, 0] = torch.arange(
            extra_indices.shape[0],
            dtype=torch.int32,
            device=extra_indices.device,
        )
        return
    if pattern == "first_zero_all_rows":
        extra_indices[:, 0] = 0
        return
    if pattern == "first_valid_two_rows":
        extra_indices[: min(2, extra_indices.shape[0]), 0] = 0
        return
    raise ValueError(f"unknown pattern {pattern!r}")


def _check_case(
    *,
    extra_mode: str,
    main_pattern: str,
    pattern: str,
    rows: int,
    heads: int,
    width: int,
    pages: int,
    extra_pages: int,
    seed: int,
) -> dict[str, object]:
    case = _make_case(
        rows=rows,
        heads=heads,
        width=width,
        pages=pages,
        main_page_block=256,
        main_physical_stride=149760,
        q_scale=0.06,
        k_nope_scale=0.20,
        k_rope_scale=0.04,
        extra_mode=extra_mode,
        extra_pages=extra_pages,
        seed=seed,
    )
    _apply_main_pattern(case=case, pattern=main_pattern)
    _apply_extra_pattern(case=case, pattern=pattern)

    sm_scale = _MLA_HEAD_DIM**-0.5
    v1_out, v1_lse = _run_v1(
        q=case["q"],
        cache=case["cache"],
        indices=case["indices"],
        active=case["active"],
        sink=case["sink"],
        extra_cache=case.get("extra_cache"),
        extra_indices=case.get("extra_indices"),
        extra_active=case.get("extra_active"),
        sm_scale=sm_scale,
    )
    b12x_out, b12x_lse = _run_b12x(
        q=case["q"],
        cache=case["cache"],
        indices=case["indices"],
        active=case["active"],
        sink=case["sink"],
        extra_cache=case.get("extra_cache"),
        extra_indices=case.get("extra_indices"),
        extra_active=case.get("extra_active"),
        sm_scale=sm_scale,
    )
    torch.cuda.synchronize()

    out_cos = _cosine(b12x_out, v1_out)
    out_cos_real = _cosine(
        b12x_out[..., :DSV4_V_REAL_DIM],
        v1_out[..., :DSV4_V_REAL_DIM],
    )
    out_max_abs = _max_abs(b12x_out, v1_out)
    lse_max_abs = _max_abs(b12x_lse[:, 0], v1_lse[:, 0])
    correct = out_cos >= 0.999 and out_cos_real >= 0.999 and out_max_abs <= 0.01
    return {
        "extra_mode": extra_mode,
        "active_sentinel_zero": _active_sentinel_zero_policy(),
        "main_pattern": main_pattern,
        "pattern": pattern,
        "rows": rows,
        "heads": heads,
        "width": width,
        "pages": pages,
        "extra_pages": extra_pages,
        "correct": bool(correct),
        "out_cos_v1": float(out_cos),
        "out_cos_v1_real": float(out_cos_real),
        "out_max_abs_v1": float(out_max_abs),
        "lse_max_abs_v1": float(lse_max_abs),
        "main_active": [int(x) for x in case["active"].detach().cpu().tolist()],
        "main_active_prefix": [
            [int(x) for x in row[:8].detach().cpu().tolist()]
            for row in case["indices"][: min(4, rows)]
        ],
        "extra_active": None
        if case.get("extra_active") is None
        else [int(x) for x in case["extra_active"].detach().cpu().tolist()],
        "extra_active_prefix": None
        if case.get("extra_indices") is None
        else [
            [int(x) for x in row[:8].detach().cpu().tolist()]
            for row in case["extra_indices"][: min(4, rows)]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--pages", type=int, default=508)
    parser.add_argument("--extra-pages", type=int, default=5071)
    parser.add_argument("--extra-modes", default="cr4,cr128")
    parser.add_argument("--main-patterns", default="default")
    parser.add_argument(
        "--patterns",
        default="all_invalid_active1,first_valid_two_rows,first_valid_all_rows,all_invalid_active0",
    )
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if torch.cuda.get_device_capability()[0] != 12:
        raise SystemExit(f"SM120 GPU required, got {torch.cuda.get_device_capability()}")

    os.environ.setdefault("B12X_MLA_DSV4_ENABLE_KERNEL", "1")
    results = []
    for mode_idx, extra_mode in enumerate(_parse_list(args.extra_modes)):
        if extra_mode not in ("cr4", "cr128"):
            raise ValueError("--extra-modes supports cr4 and cr128")
        for main_idx, main_pattern in enumerate(_parse_list(args.main_patterns)):
            for pattern_idx, pattern in enumerate(_parse_list(args.patterns)):
                result = _check_case(
                    extra_mode=extra_mode,
                    main_pattern=main_pattern,
                    pattern=pattern,
                    rows=args.rows,
                    heads=args.heads,
                    width=args.width,
                    pages=args.pages,
                    extra_pages=args.extra_pages,
                    seed=args.seed
                    + mode_idx * 1000
                    + main_idx * 100
                    + pattern_idx,
                )
                results.append(result)
                print(
                    "RESULT "
                    f"extra={extra_mode} main={main_pattern} pattern={pattern} "
                    f"correct={result['correct']} "
                    f"out_cos_v1={result['out_cos_v1']:.9f} "
                    f"out_cos_v1_real={result['out_cos_v1_real']:.9f} "
                    f"out_max_abs_v1={result['out_max_abs_v1']:.6g} "
                    f"lse_max_abs_v1={result['lse_max_abs_v1']:.6g}"
                )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "dsv4_sparse_mla_live_contract",
        "gpu": torch.cuda.get_device_name(),
        "cuda_capability": list(torch.cuda.get_device_capability()),
        "active_sentinel_zero": _active_sentinel_zero_policy(),
        "results": results,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    if args.output_tsv is not None:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w", encoding="utf-8") as handle:
            handle.write(
                "extra_mode\tactive_sentinel_zero\tmain_pattern\tpattern\tcorrect\t"
                "out_cos_v1\tout_cos_v1_real\tout_max_abs_v1\tlse_max_abs_v1\n"
            )
            for result in results:
                handle.write(
                    f"{result['extra_mode']}\t{result['active_sentinel_zero']}\t"
                    f"{result['main_pattern']}\t"
                    f"{result['pattern']}\t"
                    f"{int(bool(result['correct']))}\t"
                    f"{result['out_cos_v1']:.9f}\t"
                    f"{result['out_cos_v1_real']:.9f}\t"
                    f"{result['out_max_abs_v1']:.9f}\t"
                    f"{result['lse_max_abs_v1']:.9f}\n"
                )
    if not all(bool(result["correct"]) for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
