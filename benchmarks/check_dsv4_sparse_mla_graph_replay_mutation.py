#!/usr/bin/env python3
"""Check DSv4 sparse MLA CUDA-graph replay with mutated live inputs.

The serving path captures B12X sparse MLA into SGLang CUDA graphs, then mutates
the graph input buffers before every replay. This harness catches stale metadata
copies by capturing once, mutating q/page-table/top-k tensors in place, and
checking that the replayed output follows the new inputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_dsv4_sparse_mla_main_only import (  # noqa: E402
    DSV4_V_HEAD_DIM,
    DSV4_V_REAL_DIM,
    EXTRA_TIER_SPECS,
    _MLA_HEAD_DIM,
    _cosine,
    _make_case,
)
from b12x.attention.mla.reference_dsv4 import sparse_mla_reference  # noqa: E402
from b12x.cute.sm120.sparse_mla_decode_dsv4 import run_dsv4_sparse_mla_decode  # noqa: E402


def _parse_ints(raw: str) -> list[int]:
    out: list[int] = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    if not out:
        raise ValueError("expected at least one integer")
    return out


def _reference(case: dict[str, torch.Tensor], *, sink: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    return sparse_mla_reference(
        q_all=case["q"][:, 0],
        kv_cache=case["cache"],
        page_table_1=case["indices"],
        active_token_counts=case["active"],
        extra_kv_cache=case.get("extra_cache"),
        extra_page_table_1=case.get("extra_indices"),
        extra_active_token_counts=case.get("extra_active"),
        sm_scale=_MLA_HEAD_DIM ** -0.5,
        v_head_dim=DSV4_V_HEAD_DIM,
        attn_sink=sink,
        return_lse=True,
    )


def _copy_case(dst: dict[str, torch.Tensor], src: dict[str, torch.Tensor]) -> None:
    for key in ("q", "indices", "active"):
        dst[key].copy_(src[key])
    for key in ("extra_indices", "extra_active"):
        if key in dst and key in src:
            dst[key].copy_(src[key])


def _apply_inactive_tail(
    case: dict[str, torch.Tensor],
    active_rows: int | None,
    *,
    poison_tail: bool,
) -> None:
    if active_rows is None:
        return
    rows = int(case["q"].shape[0])
    if not 0 <= active_rows <= rows:
        raise ValueError(f"active_rows must be in [0, {rows}], got {active_rows}")
    if active_rows == rows:
        return

    tail = slice(active_rows, None)
    case["q"][tail].zero_()
    inactive_index = 2_147_483_647 if poison_tail else -1
    case["indices"][tail].fill_(inactive_index)
    case["active"][tail].zero_()
    if "extra_indices" in case:
        case["extra_indices"][tail].fill_(inactive_index)
    if "extra_active" in case:
        case["extra_active"][tail].zero_()


def _tail_is_finite(tensor: torch.Tensor, active_rows: int | None) -> bool:
    if active_rows is None or active_rows >= int(tensor.shape[0]):
        return True
    return bool(torch.isfinite(tensor[active_rows:]).all().item())


def _tail_is_inert(
    out: torch.Tensor,
    lse: torch.Tensor,
    active_rows: int | None,
    *,
    sink_enabled: bool,
) -> bool:
    if active_rows is None or active_rows >= int(out.shape[0]):
        return True
    tail_out = out[active_rows:]
    tail_lse = lse[active_rows:]
    lse_ok = torch.isfinite(tail_lse) if sink_enabled else torch.isneginf(tail_lse)
    return bool(
        (tail_out == 0).all().item()
        and lse_ok.all().item()
    )


def _run_case(
    *,
    rows: int,
    active_rows: int | None,
    heads: int,
    width: int,
    pages: int,
    main_page_block: int,
    main_physical_stride: int,
    extra_mode: str,
    extra_pages: int,
    seed: int,
    sink_enabled: bool,
    calls_per_graph: int,
    qk_bf16: bool,
    poison_inactive_tail: bool,
) -> dict[str, Any]:
    case_a = _make_case(
        rows=rows,
        heads=heads,
        width=width,
        pages=pages,
        main_page_block=main_page_block,
        main_physical_stride=main_physical_stride,
        extra_mode=extra_mode,
        extra_pages=extra_pages,
        seed=seed,
    )
    case_b = _make_case(
        rows=rows,
        heads=heads,
        width=width,
        pages=pages,
        main_page_block=main_page_block,
        main_physical_stride=main_physical_stride,
        extra_mode=extra_mode,
        extra_pages=extra_pages,
        seed=seed + 100_003,
    )
    _apply_inactive_tail(case_a, active_rows, poison_tail=poison_inactive_tail)
    _apply_inactive_tail(case_b, active_rows, poison_tail=poison_inactive_tail)

    live = {
        key: value.clone()
        for key, value in case_a.items()
        if key in {"q", "indices", "active", "extra_indices", "extra_active"}
    }
    live["cache"] = case_a["cache"]
    if "extra_cache" in case_a:
        live["extra_cache"] = case_a["extra_cache"]
    sink = case_a["sink"] if sink_enabled else None

    def run_live_once() -> tuple[torch.Tensor, torch.Tensor]:
        return run_dsv4_sparse_mla_decode(
            q=live["q"],
            k_cache=live["cache"],
            indices=live["indices"],
            topk_length=live["active"],
            attn_sink=sink,
            sm_scale=_MLA_HEAD_DIM ** -0.5,
            v_head_dim=DSV4_V_HEAD_DIM,
            extra_k_cache=live.get("extra_cache"),
            extra_indices=live.get("extra_indices"),
            extra_topk_length=live.get("extra_active"),
            qk_bf16=qk_bf16,
        )

    def run_live() -> tuple[torch.Tensor, torch.Tensor]:
        out = None
        lse = None
        for _ in range(calls_per_graph):
            out, lse = run_live_once()
        assert out is not None and lse is not None
        return out, lse

    ref_a, ref_lse_a = _reference(case_a, sink=sink)
    ref_b_input = dict(case_b)
    ref_b_input["cache"] = live["cache"]
    if "extra_cache" in live:
        ref_b_input["extra_cache"] = live["extra_cache"]
    ref_b, ref_lse_b = _reference(ref_b_input, sink=sink)

    for _ in range(3):
        run_live()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out, graph_lse = run_live()
    torch.cuda.synchronize()

    graph.replay()
    torch.cuda.synchronize()
    out_a = graph_out.clone()
    lse_a = graph_lse.clone()

    _copy_case(live, case_b)
    graph.replay()
    torch.cuda.synchronize()
    out_b = graph_out.clone()
    lse_b = graph_lse.clone()

    _copy_case(live, case_a)
    graph.replay()
    torch.cuda.synchronize()
    out_a2 = graph_out.clone()
    lse_a2 = graph_lse.clone()

    active_row_count = rows if active_rows is None else active_rows

    def out_cos_real(out: torch.Tensor, ref: torch.Tensor) -> float:
        if active_row_count == 0:
            return 1.0
        return _cosine(
            out[:active_row_count, ..., :DSV4_V_REAL_DIM],
            ref[:active_row_count].unsqueeze(1)[..., :DSV4_V_REAL_DIM],
        )

    def out_cos_full(out: torch.Tensor, ref: torch.Tensor) -> float:
        if active_row_count == 0:
            return 1.0
        return _cosine(out[:active_row_count], ref[:active_row_count].unsqueeze(1))

    out_a_cos_ref_real = out_cos_real(out_a, ref_a)
    out_b_cos_ref_real = out_cos_real(out_b, ref_b)
    out_b_cos_a_ref_real = out_cos_real(out_b, ref_a)
    out_a2_cos_ref_real = out_cos_real(out_a2, ref_a)
    out_a_cos_ref = out_cos_full(out_a, ref_a)
    out_b_cos_ref = out_cos_full(out_b, ref_b)
    out_b_cos_a_ref = out_cos_full(out_b, ref_a)
    out_a2_cos_ref = out_cos_full(out_a2, ref_a)
    def lse_max_abs_active(lse: torch.Tensor, ref: torch.Tensor) -> float:
        if active_row_count == 0:
            return 0.0
        return float((lse[:active_row_count, 0] - ref[:active_row_count]).abs().max().item())

    lse_a_max_abs = lse_max_abs_active(lse_a, ref_lse_a)
    lse_b_max_abs = lse_max_abs_active(lse_b, ref_lse_b)
    lse_a2_max_abs = lse_max_abs_active(lse_a2, ref_lse_a)
    changed = float(
        (
            out_b[:active_row_count, ..., :DSV4_V_REAL_DIM]
            - out_a[:active_row_count, ..., :DSV4_V_REAL_DIM]
        )
        .abs()
        .max()
        .item()
    ) if active_row_count > 0 else 0.0
    max_abs_b_ref = float(
        (out_b[:active_row_count] - ref_b[:active_row_count].unsqueeze(1))
        .abs()
        .max()
        .item()
    ) if active_row_count > 0 else 0.0
    tail_out_max_abs = (
        float(out_b[active_rows:].abs().max().item())
        if active_rows is not None and active_rows < rows
        else 0.0
    )
    tail_lse_all_neginf = (
        bool(torch.isneginf(lse_b[active_rows:]).all().item())
        if active_rows is not None and active_rows < rows
        else True
    )
    tail_lse_all_finite = (
        bool(torch.isfinite(lse_b[active_rows:]).all().item())
        if active_rows is not None and active_rows < rows
        else True
    )
    active_rows_changed = changed > 0.0 if active_row_count > 0 else True
    active_rows_follow_mutation = (
        out_b_cos_ref >= out_b_cos_a_ref if active_row_count > 0 else True
    )
    passed = (
        out_a_cos_ref >= 0.999
        and out_b_cos_ref >= 0.999
        and out_a2_cos_ref >= 0.999
        and lse_a_max_abs <= 0.02
        and lse_b_max_abs <= 0.02
        and lse_a2_max_abs <= 0.02
        and active_rows_changed
        and active_rows_follow_mutation
        and _tail_is_finite(out_a, active_rows)
        and _tail_is_finite(out_b, active_rows)
        and _tail_is_finite(out_a2, active_rows)
        and _tail_is_inert(out_a, lse_a, active_rows, sink_enabled=sink_enabled)
        and _tail_is_inert(out_b, lse_b, active_rows, sink_enabled=sink_enabled)
        and _tail_is_inert(out_a2, lse_a2, active_rows, sink_enabled=sink_enabled)
    )
    return {
        "rows": rows,
        "active_rows": active_row_count,
        "padded_rows": rows - active_row_count,
        "heads": heads,
        "width": width,
        "pages": pages,
        "main_page_block": main_page_block,
        "main_physical_stride": main_physical_stride,
        "extra_mode": extra_mode,
        "extra_pages": extra_pages if extra_mode != "none" else 0,
        "sink": sink_enabled,
        "calls_per_graph": calls_per_graph,
        "b12x_qk_bf16": qk_bf16,
        "poison_inactive_tail": poison_inactive_tail,
        "passed": bool(passed),
        "out_a_cos_ref": out_a_cos_ref,
        "out_b_cos_ref": out_b_cos_ref,
        "out_b_cos_a_ref": out_b_cos_a_ref,
        "out_a2_cos_ref": out_a2_cos_ref,
        "out_a_cos_ref_real": out_a_cos_ref_real,
        "out_b_cos_ref_real": out_b_cos_ref_real,
        "out_b_cos_a_ref_real": out_b_cos_a_ref_real,
        "out_a2_cos_ref_real": out_a2_cos_ref_real,
        "lse_a_max_abs": lse_a_max_abs,
        "lse_b_max_abs": lse_b_max_abs,
        "lse_a2_max_abs": lse_a2_max_abs,
        "out_b_max_abs_ref": max_abs_b_ref,
        "out_b_vs_a_max_abs": changed,
        "tail_out_max_abs": tail_out_max_abs,
        "tail_lse_all_neginf": tail_lse_all_neginf,
        "tail_lse_all_finite": tail_lse_all_finite,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="16,64")
    parser.add_argument(
        "--active-rows",
        type=int,
        help=(
            "Live rows inside each graph-capacity row shape. Rows after this "
            "count are zero-active padded rows with page indices set to -1."
        ),
    )
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--pages", type=int, default=508)
    parser.add_argument(
        "--main-page-block",
        type=int,
        default=256,
        help="Logical main-tier tokens per page. Use 128 for DSv4 SWA and 256 for full pages.",
    )
    parser.add_argument(
        "--main-physical-stride",
        type=int,
        default=149760,
        help="Physical bytes per main-tier page. DSv4 SWA uses 74880; full pages use 149760.",
    )
    parser.add_argument("--extra-modes", default="none,cr4,cr128")
    parser.add_argument("--extra-pages", type=int, default=5074)
    parser.add_argument("--sink-modes", default="on")
    parser.add_argument("--calls-per-graph", type=int, default=1)
    parser.add_argument(
        "--b12x-qk-bf16",
        action="store_true",
        help="Use BF16 QK in the B12X sparse MLA path, matching serving target-verify runs.",
    )
    parser.add_argument(
        "--poison-inactive-tail",
        action="store_true",
        help="Fill graph-padded inactive rows with out-of-range page indices; the kernel must not read them.",
    )
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if torch.cuda.get_device_capability()[0] != 12:
        raise SystemExit(f"SM120 GPU required, got {torch.cuda.get_device_capability()}")

    os.environ.setdefault("B12X_MLA_DSV4_ENABLE_KERNEL", "1")
    if args.calls_per_graph <= 0:
        raise ValueError("--calls-per-graph must be positive")
    rows = _parse_ints(args.rows)
    extra_modes = [
        item.strip().lower()
        for item in args.extra_modes.replace(";", ",").split(",")
        if item.strip()
    ]
    for mode in extra_modes:
        if mode not in EXTRA_TIER_SPECS:
            raise ValueError(f"unknown extra mode {mode!r}")
    sink_modes: list[bool] = []
    for item in args.sink_modes.replace(";", ",").split(","):
        mode = item.strip().lower()
        if mode in ("1", "true", "yes", "on"):
            sink_modes.append(True)
        elif mode in ("0", "false", "no", "off"):
            sink_modes.append(False)
        elif mode:
            raise ValueError(f"unknown sink mode {mode!r}")
    if not sink_modes:
        raise ValueError("--sink-modes must include on/off")

    results: list[dict[str, Any]] = []
    for row_idx, row_count in enumerate(rows):
        for mode_idx, extra_mode in enumerate(dict.fromkeys(extra_modes)):
            for sink_idx, sink_enabled in enumerate(dict.fromkeys(sink_modes)):
                result = _run_case(
                    rows=row_count,
                    active_rows=args.active_rows,
                    heads=args.heads,
                    width=args.width,
                    pages=args.pages,
                    main_page_block=args.main_page_block,
                    main_physical_stride=args.main_physical_stride,
                    extra_mode=extra_mode,
                    extra_pages=args.extra_pages,
                    seed=args.seed + row_idx * 1000 + mode_idx * 100 + sink_idx * 10,
                    sink_enabled=sink_enabled,
                    calls_per_graph=args.calls_per_graph,
                    qk_bf16=args.b12x_qk_bf16,
                    poison_inactive_tail=args.poison_inactive_tail,
                )
                results.append(result)
                print(
                    "RESULT "
                    f"rows={row_count} extra={extra_mode} sink={int(sink_enabled)} "
                    f"active_rows={result['active_rows']} "
                    f"padded_rows={result['padded_rows']} "
                    f"main_page_block={args.main_page_block} "
                    f"main_stride={args.main_physical_stride} "
                    f"calls_per_graph={args.calls_per_graph} "
                    f"poison_tail={int(args.poison_inactive_tail)} "
                    f"passed={result['passed']} "
                    f"b_cos={result['out_b_cos_ref']:.6f} "
                    f"b_cos_real={result['out_b_cos_ref_real']:.6f} "
                    f"b_vs_a_cos={result['out_b_cos_a_ref']:.6f} "
                    f"b_lse={result['lse_b_max_abs']:.6g} "
                    f"changed={result['out_b_vs_a_max_abs']:.6g}"
                )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "dsv4_sparse_mla_graph_replay_mutation",
        "gpu": torch.cuda.get_device_name(),
        "cuda_capability": list(torch.cuda.get_device_capability()),
        "env": {
            "B12X_MLA_DSV4_ENABLE_KERNEL": os.environ.get("B12X_MLA_DSV4_ENABLE_KERNEL"),
            "B12X_MLA_FORCE_REFERENCE": os.environ.get("B12X_MLA_FORCE_REFERENCE"),
        },
        "calls_per_graph": args.calls_per_graph,
        "b12x_qk_bf16": args.b12x_qk_bf16,
        "poison_inactive_tail": args.poison_inactive_tail,
        "active_rows": args.active_rows,
        "main_page_block": args.main_page_block,
        "main_physical_stride": args.main_physical_stride,
        "results": results,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    if args.output_tsv is not None:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w", encoding="utf-8") as handle:
            handle.write(
                "rows\theads\twidth\tmain_page_block\tmain_physical_stride\textra_mode\textra_pages\tsink\tpassed\t"
                "active_rows\tpadded_rows\tcalls_per_graph\tb12x_qk_bf16\tpoison_inactive_tail\tout_a_cos_ref\tout_b_cos_ref\tout_b_cos_a_ref\tout_a2_cos_ref\t"
                "out_b_cos_ref_real\tlse_a_max_abs\tlse_b_max_abs\tlse_a2_max_abs\t"
                "out_b_max_abs_ref\tout_b_vs_a_max_abs\ttail_out_max_abs\ttail_lse_all_neginf\ttail_lse_all_finite\n"
            )
            for result in results:
                handle.write(
                    f"{result['rows']}\t{result['heads']}\t{result['width']}\t"
                    f"{result['main_page_block']}\t{result['main_physical_stride']}\t"
                    f"{result['extra_mode']}\t{result['extra_pages']}\t"
                    f"{int(result['sink'])}\t{str(result['passed']).lower()}\t"
                    f"{result['active_rows']}\t{result['padded_rows']}\t"
                    f"{result['calls_per_graph']}\t{int(result['b12x_qk_bf16'])}\t"
                    f"{int(result['poison_inactive_tail'])}\t"
                    f"{result['out_a_cos_ref']:.10f}\t{result['out_b_cos_ref']:.10f}\t"
                    f"{result['out_b_cos_a_ref']:.10f}\t{result['out_a2_cos_ref']:.10f}\t"
                    f"{result['out_b_cos_ref_real']:.10f}\t"
                    f"{result['lse_a_max_abs']:.8f}\t{result['lse_b_max_abs']:.8f}\t"
                    f"{result['lse_a2_max_abs']:.8f}\t{result['out_b_max_abs_ref']:.8f}\t"
                    f"{result['out_b_vs_a_max_abs']:.8f}\t{result['tail_out_max_abs']:.8f}\t"
                    f"{int(result['tail_lse_all_neginf'])}\t{int(result['tail_lse_all_finite'])}\n"
                )
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
