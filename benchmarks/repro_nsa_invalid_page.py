#!/usr/bin/env python3
"""Reproduce DSv4/B12X NSA indexer page-table contract failures.

This is a crash reproducer, not a speed benchmark. Run one case per process
when testing expected CUDA illegal-address failures because CUDA error 700 can
poison the process context after it is observed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from b12x.integration.nsa_indexer import (
    NSAIndexerPagedDecodeMetadata,
    clear_nsa_indexer_caches,
    get_paged_mqa_logits_metadata,
    pack_nsa_index_k_cache_reference,
    sparse_nsa_index_decode_logits_paged,
    sparse_nsa_paged_logits_reference,
    uses_paged_mqa_schedule_metadata,
)

from benchmarks.common import require_sm120


INDEX_HEAD_DIM = 128
PAGE_SIZE = 64


def _align_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _make_inputs(
    *,
    rows: int,
    num_heads: int,
    cache_len: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    width_tokens = _align_up(max(cache_len, width), PAGE_SIZE)
    num_pages = width_tokens // PAGE_SIZE

    q = torch.full(
        (rows, num_heads, INDEX_HEAD_DIM),
        0.5,
        dtype=torch.float32,
        device=device,
    ).to(torch.float8_e4m3fn)
    weights = torch.ones((rows, num_heads, 1), dtype=torch.float32, device=device)

    k = torch.linspace(
        0.25,
        1.25,
        width_tokens,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(1)
    k = k.expand(-1, INDEX_HEAD_DIM).contiguous()
    index_k_cache = pack_nsa_index_k_cache_reference(k, page_size=PAGE_SIZE)

    page_ids = torch.arange(num_pages, dtype=torch.int32, device=device)
    real_page_table = page_ids.unsqueeze(0).expand(rows, -1).contiguous()
    seqlens = torch.full((rows,), cache_len, dtype=torch.int32, device=device)
    return q, weights, index_k_cache, real_page_table, seqlens


def _metadata(
    *,
    real_page_table: torch.Tensor,
    seqlens: torch.Tensor,
) -> NSAIndexerPagedDecodeMetadata:
    schedule = None
    if uses_paged_mqa_schedule_metadata(
        q_rows=real_page_table.shape[0],
        max_pages=real_page_table.shape[1],
    ):
        schedule = get_paged_mqa_logits_metadata(seqlens, PAGE_SIZE)
    return NSAIndexerPagedDecodeMetadata(
        real_page_table=real_page_table,
        cache_seqlens_int32=seqlens,
        paged_mqa_schedule_metadata=schedule,
    )


def _run_logits(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    real_page_table: torch.Tensor,
    seqlens: torch.Tensor,
) -> torch.Tensor:
    return sparse_nsa_index_decode_logits_paged(
        q_fp8=q,
        weights=weights,
        index_k_cache=index_k_cache,
        metadata=_metadata(real_page_table=real_page_table, seqlens=seqlens),
        page_size=PAGE_SIZE,
    )


def _check_valid(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    real_page_table: torch.Tensor,
    seqlens: torch.Tensor,
) -> None:
    actual = _run_logits(
        q=q,
        weights=weights,
        index_k_cache=index_k_cache,
        real_page_table=real_page_table,
        seqlens=seqlens,
    )
    expected = sparse_nsa_paged_logits_reference(
        q_fp8=q,
        weights=weights,
        index_k_cache=index_k_cache,
        real_page_table=real_page_table,
        query_row_to_batch=torch.arange(real_page_table.shape[0], dtype=torch.int32, device=q.device),
        seqlens_per_query=seqlens,
        page_size=PAGE_SIZE,
    )
    torch.cuda.synchronize()
    if not torch.equal(actual, expected):
        mismatch = int((actual != expected).sum().item())
        raise AssertionError(f"valid case mismatch: {mismatch} logits differ")


def _capture_valid_graph(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    real_page_table: torch.Tensor,
    seqlens: torch.Tensor,
    warmup: int,
) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
    clear_nsa_indexer_caches()
    logits_holder: dict[str, torch.Tensor] = {}

    def run() -> None:
        logits_holder["logits"] = _run_logits(
            q=q,
            weights=weights,
            index_k_cache=index_k_cache,
            real_page_table=real_page_table,
            seqlens=seqlens,
        )

    for _ in range(warmup):
        run()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()
    return graph, logits_holder["logits"]


def _inject_invalid_page(
    *,
    real_page_table: torch.Tensor,
    seqlens: torch.Tensor,
    index_k_cache: torch.Tensor,
    row: int,
    page_col: int,
    live: bool,
    bad_page: int | None,
) -> dict[str, int | bool]:
    if bad_page is None:
        bad_page = int(index_k_cache.shape[0])
    else:
        bad_page = int(bad_page)
    real_page_table[row, page_col] = bad_page
    if live:
        min_live = min(real_page_table.shape[1] * PAGE_SIZE, (page_col + 1) * PAGE_SIZE)
        seqlens[row] = max(int(seqlens[row].item()), min_live)
    else:
        seqlens[row] = 0
    torch.cuda.synchronize()
    return {
        "row": row,
        "page_col": page_col,
        "bad_page": bad_page,
        "num_pages": int(index_k_cache.shape[0]),
        "seq_len": int(seqlens[row].item()),
        "live": live,
    }


def _assert_page_is_neg_inf(
    *,
    logits: torch.Tensor,
    row: int,
    page_col: int,
    seq_len: int,
) -> None:
    start = page_col * PAGE_SIZE
    end = min(start + PAGE_SIZE, seq_len, logits.shape[1])
    if end <= start:
        return
    page = logits[row, start:end]
    if not bool(torch.isneginf(page).all().item()):
        finite = int(torch.isfinite(page).sum().item())
        raise AssertionError(
            f"invalid page logits were not all -inf for row={row} "
            f"page_col={page_col} range=[{start}, {end}); finite={finite}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("valid", "invalid-live-eager", "invalid-live-graph", "invalid-padded-graph"),
        required=True,
    )
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=64)
    parser.add_argument("--cache-len", type=int, default=8192)
    parser.add_argument("--width", type=int, default=8192)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--replays", type=int, default=1)
    parser.add_argument("--row", type=int, default=-1)
    parser.add_argument("--page-col", type=int, default=-1)
    parser.add_argument(
        "--bad-page",
        type=int,
        default=-1,
        help="invalid page id to inject; default is exactly index_k_cache.shape[0]",
    )
    args = parser.parse_args()

    if args.rows <= 0:
        raise SystemExit("--rows must be positive")
    if args.num_heads <= 0:
        raise SystemExit("--num-heads must be positive")

    device = require_sm120()
    q, weights, index_k_cache, real_page_table, seqlens = _make_inputs(
        rows=args.rows,
        num_heads=args.num_heads,
        cache_len=args.cache_len,
        width=args.width,
        device=device,
    )
    page_col = args.page_col
    if page_col < 0:
        page_col = min(real_page_table.shape[1] - 1, max(0, args.cache_len // PAGE_SIZE - 1))
    row = args.row if args.row >= 0 else args.rows - 1
    if not (0 <= row < args.rows):
        raise SystemExit(f"--row must be in [0, {args.rows}), got {args.row}")
    if not (0 <= page_col < real_page_table.shape[1]):
        raise SystemExit(f"--page-col must be in [0, {real_page_table.shape[1]}), got {page_col}")
    bad_page = None if args.bad_page < 0 else args.bad_page

    print(
        json.dumps(
            {
                "case": args.case,
                "rows": args.rows,
                "num_heads": args.num_heads,
                "cache_len": args.cache_len,
                "width_tokens": real_page_table.shape[1] * PAGE_SIZE,
                "num_pages": int(index_k_cache.shape[0]),
                "schedule_metadata": uses_paged_mqa_schedule_metadata(
                    q_rows=args.rows,
                    max_pages=real_page_table.shape[1],
                ),
                "device": str(device),
                "cuda_graph": args.case.endswith("-graph") or args.case == "valid",
            }
        ),
        flush=True,
    )

    if args.case == "valid":
        _check_valid(
            q=q,
            weights=weights,
            index_k_cache=index_k_cache,
            real_page_table=real_page_table,
            seqlens=seqlens,
        )
        graph, graph_logits = _capture_valid_graph(
            q=q,
            weights=weights,
            index_k_cache=index_k_cache,
            real_page_table=real_page_table,
            seqlens=seqlens,
            warmup=args.warmup,
        )
        for _ in range(args.replays):
            graph.replay()
        torch.cuda.synchronize()
        expected = sparse_nsa_paged_logits_reference(
            q_fp8=q,
            weights=weights,
            index_k_cache=index_k_cache,
            real_page_table=real_page_table,
            query_row_to_batch=torch.arange(
                real_page_table.shape[0], dtype=torch.int32, device=q.device
            ),
            seqlens_per_query=seqlens,
            page_size=PAGE_SIZE,
        )
        if not torch.equal(graph_logits, expected):
            mismatch = int((graph_logits != expected).sum().item())
            raise AssertionError(f"valid graph case mismatch: {mismatch} logits differ")
        print(json.dumps({"status": "ok"}), flush=True)
        return

    if args.case == "invalid-live-eager":
        detail = _inject_invalid_page(
            real_page_table=real_page_table,
            seqlens=seqlens,
            index_k_cache=index_k_cache,
            row=row,
            page_col=page_col,
            live=True,
            bad_page=bad_page,
        )
        print(json.dumps({"inject": detail}), flush=True)
        logits = _run_logits(
            q=q,
            weights=weights,
            index_k_cache=index_k_cache,
            real_page_table=real_page_table,
            seqlens=seqlens,
        )
        torch.cuda.synchronize()
        _assert_page_is_neg_inf(
            logits=logits,
            row=row,
            page_col=page_col,
            seq_len=int(seqlens[row].item()),
        )
        print(json.dumps({"status": "ok"}), flush=True)
        return

    graph, graph_logits = _capture_valid_graph(
        q=q,
        weights=weights,
        index_k_cache=index_k_cache,
        real_page_table=real_page_table,
        seqlens=seqlens,
        warmup=args.warmup,
    )
    detail = _inject_invalid_page(
        real_page_table=real_page_table,
        seqlens=seqlens,
        index_k_cache=index_k_cache,
        row=row,
        page_col=page_col,
        live=args.case == "invalid-live-graph",
        bad_page=bad_page,
    )
    print(json.dumps({"inject": detail}), flush=True)
    for _ in range(args.replays):
        graph.replay()
    torch.cuda.synchronize()
    if args.case == "invalid-live-graph":
        _assert_page_is_neg_inf(
            logits=graph_logits,
            row=row,
            page_col=page_col,
            seq_len=int(seqlens[row].item()),
        )
    print(json.dumps({"status": "ok"}), flush=True)


if __name__ == "__main__":
    main()
