#!/usr/bin/env python3
"""Drift probe for DSv4 sparse MLA fast MXFP8-QK vs BF16-QK/reference.

This microbench reuses live sparse-MLA shapes and compares:
1) B12X fast path (MXFP8-QK)
2) B12X debug path (BF16-QK)
3) reference sparse decode

It reports both speed and drift-sensitive metrics beyond cosine:
- LSE max/mean deltas
- per-head argmax-token agreement against reference
- top-k token overlap against reference scores
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


sys.path.insert(0, str(_repo_root()))

from benchmarks.benchmark_dsv4_sparse_mla_main_only import (  # noqa: E402
    DSV4_V_HEAD_DIM,
    DSV4_V_REAL_DIM,
    _cosine,
    _event_bench,
    _make_case,
)
from b12x.attention.mla.reference_dsv4 import _MLA_HEAD_DIM, sparse_mla_reference  # noqa: E402
from b12x.cute.sm120.sparse_mla_decode_dsv4 import run_dsv4_sparse_mla_decode  # noqa: E402


def _parse_int_list(raw: str) -> list[int]:
    out: list[int] = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    if not out:
        raise ValueError("expected at least one integer")
    return out


def _valid_indices_row(indices: torch.Tensor, active: torch.Tensor | None, row: int, num_kv: int) -> torch.Tensor:
    valid = indices[row]
    if active is not None:
        token_end = max(0, min(int(active[row].item()), int(valid.shape[0])))
        valid = valid[:token_end]
    return valid[(valid >= 0) & (valid < num_kv)]


def _ref_score_stats(
    *,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    active: torch.Tensor | None,
    extra_kv_cache: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    extra_active: torch.Tensor | None,
    sm_scale: float,
    topk_probe: int,
    correction_topk: list[int],
    correction_tile_size: int,
    attn_sink: torch.Tensor | None,
    v_head_dim: int,
) -> dict[str, object]:
    from b12x.attention.mla.reference_dsv4 import unpack_mla_kv_pages_reference

    main_k = unpack_mla_kv_pages_reference(kv_cache).to(torch.float32)
    extra_k = (
        None if extra_kv_cache is None else unpack_mla_kv_pages_reference(extra_kv_cache).to(torch.float32)
    )
    q_f = q_all.to(torch.float32)

    argmax_agree = 0
    overlap_sum = 0.0
    total_heads = 0
    score_abs_mean_sum = 0.0
    score_abs_max_sum = 0.0
    proxy_lse_abs_sum = 0.0
    proxy_lse_signed_sum = 0.0
    proxy_lse_max_abs = 0.0
    lse_count = 0
    alpha_values = [0.80 + 0.025 * i for i in range(17)]
    alpha_abs_sum = [0.0 for _ in alpha_values]
    alpha_max_abs = [0.0 for _ in alpha_values]
    correction_topk = sorted({n for n in correction_topk if n > 0})
    correction_tile_size = max(1, int(correction_tile_size))
    real_dim = min(DSV4_V_REAL_DIM, int(v_head_dim))

    def _empty_correction_acc() -> dict[str, dict[int, float]]:
        return {
            "argmax_agree": {n: 0.0 for n in correction_topk},
            "overlap_sum": {n: 0.0 for n in correction_topk},
            "lse_abs_sum": {n: 0.0 for n in correction_topk},
            "lse_signed_sum": {n: 0.0 for n in correction_topk},
            "lse_max_abs": {n: 0.0 for n in correction_topk},
            "lse_count": {n: 0.0 for n in correction_topk},
            "out_abs_sum": {n: 0.0 for n in correction_topk},
            "out_max_abs": {n: 0.0 for n in correction_topk},
            "out_count": {n: 0.0 for n in correction_topk},
            "out_dot": {n: 0.0 for n in correction_topk},
            "out_norm": {n: 0.0 for n in correction_topk},
            "out_ref_norm": {n: 0.0 for n in correction_topk},
            "out_real_abs_sum": {n: 0.0 for n in correction_topk},
            "out_real_max_abs": {n: 0.0 for n in correction_topk},
            "out_real_count": {n: 0.0 for n in correction_topk},
            "out_real_dot": {n: 0.0 for n in correction_topk},
            "out_real_norm": {n: 0.0 for n in correction_topk},
            "out_real_ref_norm": {n: 0.0 for n in correction_topk},
        }

    correction_acc = _empty_correction_acc()
    tile_correction_acc = _empty_correction_acc()
    global_union16_sizes: dict[int, list[int]] = {n: [] for n in correction_topk}
    global_union16_widths: dict[int, list[int]] = {n: [] for n in correction_topk}
    global_union16_caps: dict[int, list[int]] = {n: [] for n in correction_topk}
    _fp8_e4m3_max = float(torch.finfo(torch.float8_e4m3fn).max)
    rows = int(q_f.shape[0])
    heads = int(q_f.shape[1])
    sink_f = None if attn_sink is None else attn_sink.to(torch.float32)

    def _row_output(score_tensor: torch.Tensor, value_tensor: torch.Tensor, raw_lse: torch.Tensor) -> torch.Tensor:
        probs = torch.exp(score_tensor - raw_lse.unsqueeze(-1))
        row_out = torch.matmul(probs, value_tensor)
        if sink_f is not None:
            sink_scale = 1.0 / (1.0 + torch.exp(sink_f - raw_lse))
            row_out = row_out * sink_scale.unsqueeze(-1)
        return row_out

    def _record_correction(
        acc: dict[str, dict[int, float]],
        n: int,
        corrected: torch.Tensor,
        ref_lse: torch.Tensor,
        ref_top: torch.Tensor,
        local_k: int,
        value_tensor: torch.Tensor,
        ref_row_out: torch.Tensor,
    ) -> None:
        corrected_lse = torch.logsumexp(corrected, dim=-1)
        corrected_lse_diff = corrected_lse - ref_lse
        acc["lse_abs_sum"][n] += float(corrected_lse_diff.abs().sum().item())
        acc["lse_signed_sum"][n] += float(corrected_lse_diff.sum().item())
        acc["lse_max_abs"][n] = max(
            acc["lse_max_abs"][n],
            float(corrected_lse_diff.abs().max().item()),
        )
        acc["lse_count"][n] += float(corrected_lse_diff.numel())

        corrected_top = torch.topk(corrected, k=local_k, dim=-1).indices
        acc["argmax_agree"][n] += float((ref_top[:, 0] == corrected_top[:, 0]).sum().item())
        for h in range(heads):
            a = set(int(x) for x in ref_top[h].tolist())
            b = set(int(x) for x in corrected_top[h].tolist())
            acc["overlap_sum"][n] += float(len(a & b)) / float(local_k)

        corrected_out = _row_output(corrected, value_tensor, corrected_lse)
        out_diff = (corrected_out - ref_row_out).abs()
        acc["out_abs_sum"][n] += float(out_diff.sum().item())
        acc["out_max_abs"][n] = max(acc["out_max_abs"][n], float(out_diff.max().item()))
        acc["out_count"][n] += float(out_diff.numel())
        corrected_flat = corrected_out.reshape(-1)
        ref_flat = ref_row_out.reshape(-1)
        acc["out_dot"][n] += float((corrected_flat * ref_flat).sum().item())
        acc["out_norm"][n] += float((corrected_flat * corrected_flat).sum().item())
        acc["out_ref_norm"][n] += float((ref_flat * ref_flat).sum().item())

        real_diff = out_diff[:, :real_dim]
        acc["out_real_abs_sum"][n] += float(real_diff.sum().item())
        acc["out_real_max_abs"][n] = max(
            acc["out_real_max_abs"][n],
            float(real_diff.max().item()),
        )
        acc["out_real_count"][n] += float(real_diff.numel())
        corrected_real = corrected_out[:, :real_dim].reshape(-1)
        ref_real = ref_row_out[:, :real_dim].reshape(-1)
        acc["out_real_dot"][n] += float((corrected_real * ref_real).sum().item())
        acc["out_real_norm"][n] += float((corrected_real * corrected_real).sum().item())
        acc["out_real_ref_norm"][n] += float((ref_real * ref_real).sum().item())

    def _apply_global_correction(fast_scores: torch.Tensor, exact_scores: torch.Tensor, n: int) -> torch.Tensor:
        correction_k = min(n, int(exact_scores.shape[-1]))
        corrected = fast_scores.clone()
        if correction_k > 0:
            correction_idx = torch.topk(fast_scores, k=correction_k, dim=-1).indices
            corrected.scatter_(-1, correction_idx, exact_scores.gather(-1, correction_idx))
        return corrected

    def _record_global_union16(fast_scores: torch.Tensor, n: int) -> None:
        """Track how many unique tokens a 16-head CTA would need to recompute.

        The numerical proxy corrects top-N independently per head. A production
        tensor-core exact-score pass would need a common K tile for the 16 heads
        in one CTA. If the per-head top-N union is large, the apparently cheap
        global correction is not actually cheap to implement.
        """
        correction_k = min(n, int(fast_scores.shape[-1]))
        if correction_k <= 0:
            return
        correction_idx = torch.topk(fast_scores, k=correction_k, dim=-1).indices
        for head_start in range(0, heads, 16):
            head_end = min(head_start + 16, heads)
            head_count = head_end - head_start
            union_size = int(torch.unique(correction_idx[head_start:head_end]).numel())
            global_union16_sizes[n].append(union_size)
            global_union16_widths[n].append(int(fast_scores.shape[-1]))
            global_union16_caps[n].append(min(int(fast_scores.shape[-1]), correction_k * head_count))

    def _apply_tile_correction(fast_scores: torch.Tensor, exact_scores: torch.Tensor, n: int) -> torch.Tensor:
        corrected = fast_scores.clone()
        total_tokens = int(exact_scores.shape[-1])
        for start in range(0, total_tokens, correction_tile_size):
            end = min(start + correction_tile_size, total_tokens)
            correction_k = min(n, end - start)
            if correction_k <= 0:
                continue
            tile_idx = torch.topk(fast_scores[:, start:end], k=correction_k, dim=-1).indices + start
            corrected.scatter_(-1, tile_idx, exact_scores.gather(-1, tile_idx))
        return corrected

    def _finalize_correction_acc(acc: dict[str, dict[int, float]]) -> dict[str, dict[str, float]]:
        finalized: dict[str, dict[str, float]] = {}
        for n in correction_topk:
            out_cos = acc["out_dot"][n] / (
                max(acc["out_norm"][n], 1.0e-30) ** 0.5
                * max(acc["out_ref_norm"][n], 1.0e-30) ** 0.5
            )
            out_real_cos = acc["out_real_dot"][n] / (
                max(acc["out_real_norm"][n], 1.0e-30) ** 0.5
                * max(acc["out_real_ref_norm"][n], 1.0e-30) ** 0.5
            )
            finalized[str(n)] = {
                "argmax_agree": acc["argmax_agree"][n] / denom,
                "topk_overlap": acc["overlap_sum"][n] / denom,
                "lse_mean_abs": acc["lse_abs_sum"][n] / float(max(acc["lse_count"][n], 1.0)),
                "lse_mean_signed": acc["lse_signed_sum"][n] / float(max(acc["lse_count"][n], 1.0)),
                "lse_max_abs": acc["lse_max_abs"][n],
                "out_mean_abs": acc["out_abs_sum"][n] / float(max(acc["out_count"][n], 1.0)),
                "out_max_abs": acc["out_max_abs"][n],
                "out_cos": out_cos,
                "out_real_mean_abs": acc["out_real_abs_sum"][n]
                / float(max(acc["out_real_count"][n], 1.0)),
                "out_real_max_abs": acc["out_real_max_abs"][n],
                "out_real_cos": out_real_cos,
            }
        return finalized

    def _percentile(values: list[int], pct: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
        return float(ordered[idx])

    def _finalize_union16() -> dict[str, dict[str, float]]:
        finalized: dict[str, dict[str, float]] = {}
        for n in correction_topk:
            values = global_union16_sizes[n]
            widths = global_union16_widths[n]
            caps = global_union16_caps[n]
            if values:
                mean = sum(values) / float(len(values))
                width_mean = sum(widths) / float(len(widths))
                cap_mean = sum(caps) / float(len(caps))
                finalized[str(n)] = {
                    "mean": mean,
                    "p50": _percentile(values, 50.0),
                    "p90": _percentile(values, 90.0),
                    "max": float(max(values)),
                    "total_width_mean": width_mean,
                    "max_possible_mean": cap_mean,
                    "width_fraction_mean": sum(values) / float(max(sum(widths), 1)),
                    "head_topn_union_efficiency": sum(values) / float(max(sum(caps), 1)),
                }
            else:
                finalized[str(n)] = {
                    "mean": 0.0,
                    "p50": 0.0,
                    "p90": 0.0,
                    "max": 0.0,
                    "total_width_mean": 0.0,
                    "max_possible_mean": 0.0,
                    "width_fraction_mean": 0.0,
                    "head_topn_union_efficiency": 0.0,
                }
        return finalized

    for row in range(rows):
        main_valid = _valid_indices_row(indices, active, row, int(main_k.shape[0]))
        if main_valid.numel() == 0 and extra_k is None:
            continue
        chunks = []
        if main_valid.numel() > 0:
            chunks.append(main_k.index_select(0, main_valid.to(torch.long)))
        if extra_k is not None and extra_indices is not None:
            extra_valid = _valid_indices_row(extra_indices, extra_active, row, int(extra_k.shape[0]))
            if extra_valid.numel() > 0:
                chunks.append(extra_k.index_select(0, extra_valid.to(torch.long)))
        if not chunks:
            continue
        k_sel = torch.cat(chunks, dim=0)
        v_sel = k_sel[:, :v_head_dim]
        scores = torch.matmul(q_f[row], k_sel.transpose(0, 1)) * float(sm_scale)

        # Fast B12X QK proxy: the production MXFP8 path quantizes BF16 Q NoPE
        # to E4M3 with unit scale, multiplies it by dequantized FP8 K NoPE,
        # then adds the BF16 RoPE term. This intentionally does not model MMA
        # rounding exactly; it is a cheap rank/order gate for the acceptance
        # sensitive part that cosine misses.
        q_nope = q_f[row, :, :448]
        q_rope = q_f[row, :, 448:]
        k_nope = k_sel[:, :448]
        k_rope = k_sel[:, 448:]
        q_nope_e4m3 = (
            q_nope.clamp(min=-_fp8_e4m3_max, max=_fp8_e4m3_max)
            .to(torch.float8_e4m3fn)
            .to(torch.float32)
        )
        fast_proxy_scores = (
            torch.matmul(q_nope_e4m3, k_nope.transpose(0, 1))
            + torch.matmul(q_rope, k_rope.transpose(0, 1))
        ) * float(sm_scale)

        diff = (scores - fast_proxy_scores).abs()
        score_abs_mean_sum += float(diff.mean().item())
        score_abs_max_sum += float(diff.max().item())
        ref_lse = torch.logsumexp(scores, dim=-1)
        proxy_lse = torch.logsumexp(fast_proxy_scores, dim=-1)
        proxy_lse_diff = proxy_lse - ref_lse
        proxy_lse_abs_sum += float(proxy_lse_diff.abs().sum().item())
        proxy_lse_signed_sum += float(proxy_lse_diff.sum().item())
        proxy_lse_max_abs = max(proxy_lse_max_abs, float(proxy_lse_diff.abs().max().item()))
        lse_count += int(proxy_lse_diff.numel())
        for alpha_idx, alpha in enumerate(alpha_values):
            alpha_diff = torch.logsumexp(fast_proxy_scores * alpha, dim=-1) - ref_lse
            alpha_abs_sum[alpha_idx] += float(alpha_diff.abs().sum().item())
            alpha_max_abs[alpha_idx] = max(
                alpha_max_abs[alpha_idx],
                float(alpha_diff.abs().max().item()),
            )
        local_k = min(topk_probe, int(scores.shape[-1]))
        if local_k <= 0:
            continue
        ref_row_out = _row_output(scores, v_sel, ref_lse)
        ref_top = torch.topk(scores, k=local_k, dim=-1).indices
        approx_top = torch.topk(fast_proxy_scores, k=local_k, dim=-1).indices
        argmax_agree += int((ref_top[:, 0] == approx_top[:, 0]).sum().item())
        for h in range(heads):
            a = set(int(x) for x in ref_top[h].tolist())
            b = set(int(x) for x in approx_top[h].tolist())
            overlap_sum += float(len(a & b)) / float(local_k)
        total_heads += heads
        for n in correction_topk:
            _record_global_union16(fast_proxy_scores, n)
            _record_correction(
                correction_acc,
                n,
                _apply_global_correction(fast_proxy_scores, scores, n),
                ref_lse,
                ref_top,
                local_k,
                v_sel,
                ref_row_out,
            )
            _record_correction(
                tile_correction_acc,
                n,
                _apply_tile_correction(fast_proxy_scores, scores, n),
                ref_lse,
                ref_top,
                local_k,
                v_sel,
                ref_row_out,
            )

    denom = float(max(total_heads, 1))
    best_alpha_idx = min(
        range(len(alpha_values)),
        key=lambda idx: (alpha_abs_sum[idx] / float(max(lse_count, 1)), alpha_max_abs[idx]),
    )
    out = {
        "score_proxy_argmax_agree": float(argmax_agree) / denom,
        "score_proxy_topk_overlap": overlap_sum / denom,
        "score_proxy_abs_mean": score_abs_mean_sum / float(max(rows, 1)),
        "score_proxy_abs_max_mean": score_abs_max_sum / float(max(rows, 1)),
        "score_proxy_lse_mean_abs": proxy_lse_abs_sum / float(max(lse_count, 1)),
        "score_proxy_lse_mean_signed": proxy_lse_signed_sum / float(max(lse_count, 1)),
        "score_proxy_lse_max_abs": proxy_lse_max_abs,
        "score_proxy_best_alpha": alpha_values[best_alpha_idx],
        "score_proxy_best_alpha_lse_mean_abs": alpha_abs_sum[best_alpha_idx]
        / float(max(lse_count, 1)),
        "score_proxy_best_alpha_lse_max_abs": alpha_max_abs[best_alpha_idx],
        "score_proxy_corrected": _finalize_correction_acc(correction_acc),
        f"score_proxy_tile{correction_tile_size}_corrected": _finalize_correction_acc(tile_correction_acc),
        "score_proxy_correct_union16": _finalize_union16(),
    }
    for base_key, prefix_base in (
        ("score_proxy_corrected", "score_proxy_correct"),
        (f"score_proxy_tile{correction_tile_size}_corrected", f"score_proxy_tile{correction_tile_size}_correct"),
    ):
        for n in correction_topk:
            prefix = f"{prefix_base}_top{n}"
            metrics = out[base_key][str(n)]
            for metric_name, metric_value in metrics.items():
                out[f"{prefix}_{metric_name}"] = metric_value
    for n in correction_topk:
        union_metrics = out["score_proxy_correct_union16"][str(n)]
        for metric_name, metric_value in union_metrics.items():
            out[f"score_proxy_correct_top{n}_union16_{metric_name}"] = metric_value
    return out


def _run_b12x_qk(case: dict[str, torch.Tensor], sm_scale: float, *, qk_bf16: bool) -> tuple[torch.Tensor, torch.Tensor]:
    return run_dsv4_sparse_mla_decode(
        q=case["q"],
        k_cache=case["cache"],
        indices=case["indices"],
        topk_length=case["active"],
        attn_sink=case["sink"],
        sm_scale=sm_scale,
        v_head_dim=DSV4_V_HEAD_DIM,
        extra_k_cache=case.get("extra_cache"),
        extra_indices=case.get("extra_indices"),
        extra_topk_length=case.get("extra_active"),
        qk_bf16=qk_bf16,
    )


def _bench(fn: Callable[[], object], warmup: int, iters: int) -> dict[str, float]:
    return _event_bench(fn, warmup=warmup, iters=iters, calls_per_iter=1)


def _case_result(
    *,
    rows: int,
    heads: int,
    width: int,
    pages: int,
    extra_mode: str,
    extra_pages: int,
    warmup: int,
    iters: int,
    topk_probe: int,
    correction_topk: list[int],
    correction_tile_size: int,
    q_scale: float,
    k_nope_scale: float,
    k_rope_scale: float,
    main_page_block: int,
    main_physical_stride: int,
    seed: int,
) -> dict[str, object]:
    case = _make_case(
        rows=rows,
        heads=heads,
        width=width,
        pages=pages,
        main_page_block=main_page_block,
        main_physical_stride=main_physical_stride,
        q_scale=q_scale,
        k_nope_scale=k_nope_scale,
        k_rope_scale=k_rope_scale,
        extra_mode=extra_mode,
        extra_pages=extra_pages,
        seed=seed,
    )
    sm_scale = _MLA_HEAD_DIM ** -0.5
    q_all = case["q"][:, 0]
    ref_out, ref_lse = sparse_mla_reference(
        q_all=q_all,
        kv_cache=case["cache"],
        page_table_1=case["indices"],
        active_token_counts=case["active"],
        sm_scale=sm_scale,
        v_head_dim=DSV4_V_HEAD_DIM,
        extra_kv_cache=case.get("extra_cache"),
        extra_page_table_1=case.get("extra_indices"),
        extra_active_token_counts=case.get("extra_active"),
        attn_sink=case["sink"],
        return_lse=True,
    )
    fast_out, fast_lse = _run_b12x_qk(case, sm_scale, qk_bf16=False)
    bf16_out, bf16_lse = _run_b12x_qk(case, sm_scale, qk_bf16=True)
    torch.cuda.synchronize()

    fast_timing = _bench(lambda: _run_b12x_qk(case, sm_scale, qk_bf16=False), warmup, iters)
    bf16_timing = _bench(lambda: _run_b12x_qk(case, sm_scale, qk_bf16=True), warmup, iters)

    proxy = _ref_score_stats(
        q_all=q_all,
        kv_cache=case["cache"],
        indices=case["indices"],
        active=case["active"],
        extra_kv_cache=case.get("extra_cache"),
        extra_indices=case.get("extra_indices"),
        extra_active=case.get("extra_active"),
        sm_scale=sm_scale,
        topk_probe=topk_probe,
        correction_topk=correction_topk,
        correction_tile_size=correction_tile_size,
        attn_sink=case["sink"],
        v_head_dim=DSV4_V_HEAD_DIM,
    )

    ref_u = ref_out.unsqueeze(1)
    fast_lse_2d = fast_lse[:, 0]
    bf16_lse_2d = bf16_lse[:, 0]
    return {
        "rows": rows,
        "heads": heads,
        "width": width,
        "pages": pages,
        "main_page_block": main_page_block,
        "main_physical_stride": main_physical_stride,
        "q_scale": q_scale,
        "k_nope_scale": k_nope_scale,
        "k_rope_scale": k_rope_scale,
        "extra_mode": extra_mode,
        "extra_pages": extra_pages if extra_mode != "none" else 0,
        "fast": {
            **fast_timing,
            "out_cos_ref": _cosine(fast_out, ref_u),
            "out_cos_ref_real": _cosine(fast_out[..., :DSV4_V_REAL_DIM], ref_u[..., :DSV4_V_REAL_DIM]),
            "out_cos_bf16": _cosine(fast_out, bf16_out),
            "lse_max_abs_ref": float((fast_lse_2d - ref_lse).abs().max().item()),
            "lse_mean_abs_ref": float((fast_lse_2d - ref_lse).abs().mean().item()),
            "lse_mean_signed_ref": float((fast_lse_2d - ref_lse).mean().item()),
            "lse_max_abs_bf16": float((fast_lse_2d - bf16_lse_2d).abs().max().item()),
            "max_abs_ref": float((fast_out - ref_u).abs().max().item()),
        },
        "bf16_qk": {
            **bf16_timing,
            "out_cos_ref": _cosine(bf16_out, ref_u),
            "out_cos_ref_real": _cosine(bf16_out[..., :DSV4_V_REAL_DIM], ref_u[..., :DSV4_V_REAL_DIM]),
            "lse_max_abs_ref": float((bf16_lse_2d - ref_lse).abs().max().item()),
            "lse_mean_abs_ref": float((bf16_lse_2d - ref_lse).abs().mean().item()),
            "lse_mean_signed_ref": float((bf16_lse_2d - ref_lse).mean().item()),
            "max_abs_ref": float((bf16_out - ref_u).abs().max().item()),
        },
        "speed_ratio_fast_vs_bf16": float(bf16_timing["median_us"] / fast_timing["median_us"]),
        **proxy,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="16,32")
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--pages", type=int, default=508)
    parser.add_argument("--main-page-block", type=int, default=256)
    parser.add_argument("--main-physical-stride", type=int, default=149760)
    parser.add_argument("--q-scale", type=float, default=0.06)
    parser.add_argument("--k-nope-scale", type=float, default=0.20)
    parser.add_argument("--k-rope-scale", type=float, default=0.04)
    parser.add_argument("--extra-mode", choices=("none", "cr4", "cr128"), default="none")
    parser.add_argument("--extra-pages", type=int, default=5074)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--topk-probe", type=int, default=8)
    parser.add_argument("--correction-topk", default="1,2,4,8,16")
    parser.add_argument("--correction-tile-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260514)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    args = parser.parse_args()
    correction_topk = _parse_int_list(args.correction_topk)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if torch.cuda.get_device_capability()[0] != 12:
        raise SystemExit(f"SM120 GPU required, got {torch.cuda.get_device_capability()}")
    os.environ.setdefault("B12X_MLA_DSV4_ENABLE_KERNEL", "1")

    results = []
    for idx, rows in enumerate(_parse_int_list(args.rows)):
        result = _case_result(
            rows=rows,
            heads=args.heads,
            width=args.width,
            pages=args.pages,
            extra_mode=args.extra_mode,
            extra_pages=args.extra_pages,
            warmup=args.warmup,
            iters=args.iters,
            topk_probe=args.topk_probe,
            correction_topk=correction_topk,
            correction_tile_size=args.correction_tile_size,
            q_scale=args.q_scale,
            k_nope_scale=args.k_nope_scale,
            k_rope_scale=args.k_rope_scale,
            main_page_block=args.main_page_block,
            main_physical_stride=args.main_physical_stride,
            seed=args.seed + idx,
        )
        results.append(result)
        print(
            "RESULT "
            f"rows={rows} mode={args.extra_mode} "
            f"fast_us={result['fast']['median_us']:.3f} "
            f"bf16_us={result['bf16_qk']['median_us']:.3f} "
            f"slowdown={result['speed_ratio_fast_vs_bf16']:.2f}x "
            f"fast_cos_ref={result['fast']['out_cos_ref']:.6f} "
            f"fast_lse_max_abs_ref={result['fast']['lse_max_abs_ref']:.6g} "
            f"argmax_agree={result['score_proxy_argmax_agree']:.4f} "
            f"topk_overlap={result['score_proxy_topk_overlap']:.4f} "
            f"correct_top4_lse_max={result.get('score_proxy_correct_top4_lse_max_abs', float('nan')):.6g} "
            f"correct_top8_lse_max={result.get('score_proxy_correct_top8_lse_max_abs', float('nan')):.6g} "
            f"correct_top8_union16_mean={result.get('score_proxy_correct_top8_union16_mean', float('nan')):.2f} "
            f"correct_top8_union16_p90={result.get('score_proxy_correct_top8_union16_p90', float('nan')):.2f} "
            f"tile_top8_lse_max={result.get(f'score_proxy_tile{args.correction_tile_size}_correct_top8_lse_max_abs', float('nan')):.6g} "
            f"tile_top8_out_max={result.get(f'score_proxy_tile{args.correction_tile_size}_correct_top8_out_max_abs', float('nan')):.6g}"
        )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "dsv4_sparse_mla_qk_drift",
        "gpu": torch.cuda.get_device_name(),
        "cuda_capability": list(torch.cuda.get_device_capability()),
        "env": {
            "B12X_MLA_DSV4_ENABLE_KERNEL": os.environ.get("B12X_MLA_DSV4_ENABLE_KERNEL"),
            "B12X_MLA_DEBUG_QK_BF16": os.environ.get("B12X_MLA_DEBUG_QK_BF16"),
            "B12X_MLA_DEBUG_EXTRA_BF16_N16_QK": os.environ.get("B12X_MLA_DEBUG_EXTRA_BF16_N16_QK"),
        },
        "main_page_block": args.main_page_block,
        "main_physical_stride": args.main_physical_stride,
        "q_scale": args.q_scale,
        "k_nope_scale": args.k_nope_scale,
        "k_rope_scale": args.k_rope_scale,
        "correction_topk": correction_topk,
        "correction_tile_size": args.correction_tile_size,
        "results": results,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    if args.output_tsv is not None:
        args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_tsv.open("w", encoding="utf-8") as f:
            correction_metric_names = (
                "lse_mean_abs",
                "lse_max_abs",
                "argmax_agree",
                "topk_overlap",
                "out_mean_abs",
                "out_max_abs",
                "out_cos",
                "out_real_mean_abs",
                "out_real_max_abs",
                "out_real_cos",
            )
            correction_prefixes = [
                f"score_proxy_correct_top{n}" for n in correction_topk
            ] + [
                f"score_proxy_tile{args.correction_tile_size}_correct_top{n}"
                for n in correction_topk
            ]
            correction_cols = [
                f"{prefix}_{metric_name}"
                for prefix in correction_prefixes
                for metric_name in correction_metric_names
            ]
            union_metric_names = (
                "mean",
                "p50",
                "p90",
                "max",
                "total_width_mean",
                "max_possible_mean",
                "width_fraction_mean",
                "head_topn_union_efficiency",
            )
            union_cols = [
                f"score_proxy_correct_top{n}_union16_{metric_name}"
                for n in correction_topk
                for metric_name in union_metric_names
            ]
            score_detail_cols = correction_cols + union_cols
            f.write(
                "rows\theads\twidth\tpages\tmain_page_block\tmain_physical_stride\t"
                "q_scale\tk_nope_scale\tk_rope_scale\textra_mode\textra_pages\t"
                "fast_median_us\tbf16_median_us\tspeed_ratio_fast_vs_bf16\t"
                "fast_cos_ref\tfast_lse_max_abs_ref\tfast_lse_mean_signed_ref\t"
                "bf16_lse_max_abs_ref\tbf16_lse_mean_signed_ref\t"
                "score_proxy_argmax_agree\tscore_proxy_topk_overlap\t"
                "score_proxy_abs_mean\tscore_proxy_abs_max_mean\t"
                "score_proxy_lse_mean_abs\tscore_proxy_lse_mean_signed\t"
                "score_proxy_lse_max_abs\tscore_proxy_best_alpha\t"
                "score_proxy_best_alpha_lse_mean_abs\t"
                "score_proxy_best_alpha_lse_max_abs\t"
                f"{chr(9).join(score_detail_cols)}\n"
            )
            for r in results:
                score_detail_values = []
                for col in score_detail_cols:
                    score_detail_values.append(f"{r[col]:.9f}")
                score_detail_cells = "\t".join(score_detail_values)
                f.write(
                    f"{r['rows']}\t{r['heads']}\t{r['width']}\t{r['pages']}\t"
                    f"{r['main_page_block']}\t{r['main_physical_stride']}\t"
                    f"{r['q_scale']}\t{r['k_nope_scale']}\t{r['k_rope_scale']}\t"
                    f"{r['extra_mode']}\t{r['extra_pages']}\t"
                    f"{r['fast']['median_us']:.6f}\t{r['bf16_qk']['median_us']:.6f}\t"
                    f"{r['speed_ratio_fast_vs_bf16']:.6f}\t"
                    f"{r['fast']['out_cos_ref']:.9f}\t{r['fast']['lse_max_abs_ref']:.9f}\t"
                    f"{r['fast']['lse_mean_signed_ref']:.9f}\t"
                    f"{r['bf16_qk']['lse_max_abs_ref']:.9f}\t"
                    f"{r['bf16_qk']['lse_mean_signed_ref']:.9f}\t"
                    f"{r['score_proxy_argmax_agree']:.9f}\t{r['score_proxy_topk_overlap']:.9f}\t"
                    f"{r['score_proxy_abs_mean']:.9f}\t{r['score_proxy_abs_max_mean']:.9f}\t"
                    f"{r['score_proxy_lse_mean_abs']:.9f}\t"
                    f"{r['score_proxy_lse_mean_signed']:.9f}\t"
                    f"{r['score_proxy_lse_max_abs']:.9f}\t"
                    f"{r['score_proxy_best_alpha']:.6f}\t"
                    f"{r['score_proxy_best_alpha_lse_mean_abs']:.9f}\t"
                    f"{r['score_proxy_best_alpha_lse_max_abs']:.9f}\t"
                    f"{score_detail_cells}\n"
                )


if __name__ == "__main__":
    main()
