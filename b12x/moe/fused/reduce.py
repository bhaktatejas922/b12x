"""Deterministic routed-output reducers for fused MoE kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32


class MoEPartialReduceKernel:
    """Owner-compute reducer for static MoE FC2 partials.

    The producer kernel writes one BF16 partial row per original `(token, topk)`
    pair and per FC2 reduction chunk. This finalizer owns one token/output
    vector, accumulates top-k and reduction chunks in a fixed order, and stores
    the final BF16 value once. No atomic participates in the numerical
    reduction.
    """

    def __init__(
        self,
        *,
        tokens: int,
        hidden: int,
        topk: int,
        reduce_chunks: int,
        threads: int = 256,
    ):
        if hidden % 8 != 0:
            raise ValueError("hidden must be divisible by 8")
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.topk = int(topk)
        self.reduce_chunks = int(reduce_chunks)
        self.threads = int(threads)
        self.vectors_per_row = self.hidden // 8
        self.total_vectors = self.tokens * self.vectors_per_row

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Tensor,
        topk_weights: cute.Tensor,
        output: cute.Tensor,
        stream: cuda.CUstream,
    ):
        grid_x = cute.ceil_div(self.total_vectors, self.threads)
        self.kernel(partial_output, topk_weights, output).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Tensor,
        topk_weights: cute.Tensor,
        output: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        idx = Int32(bidx) * Int32(self.threads) + Int32(tidx)
        stride = Int32(gdim_x) * Int32(self.threads)
        vectors_per_row = Int32(self.vectors_per_row)

        while idx < Int32(self.total_vectors):
            token = idx // vectors_per_row
            vector_col = idx - token * vectors_per_row
            col = vector_col * Int32(8)

            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            acc2 = cutlass.Float32(0.0)
            acc3 = cutlass.Float32(0.0)
            acc4 = cutlass.Float32(0.0)
            acc5 = cutlass.Float32(0.0)
            acc6 = cutlass.Float32(0.0)
            acc7 = cutlass.Float32(0.0)

            for slot in cutlass.range_constexpr(self.topk):
                pair_idx = token * Int32(self.topk) + Int32(slot)
                weight = topk_weights[pair_idx].to(cutlass.Float32)
                if weight != cutlass.Float32(0.0):
                    for reduce_idx in cutlass.range_constexpr(self.reduce_chunks):
                        acc0 += weight * cutlass.Float32(partial_output[reduce_idx, pair_idx, col])
                        acc1 += weight * cutlass.Float32(partial_output[reduce_idx, pair_idx, col + Int32(1)])
                        acc2 += weight * cutlass.Float32(partial_output[reduce_idx, pair_idx, col + Int32(2)])
                        acc3 += weight * cutlass.Float32(partial_output[reduce_idx, pair_idx, col + Int32(3)])
                        acc4 += weight * cutlass.Float32(partial_output[reduce_idx, pair_idx, col + Int32(4)])
                        acc5 += weight * cutlass.Float32(partial_output[reduce_idx, pair_idx, col + Int32(5)])
                        acc6 += weight * cutlass.Float32(partial_output[reduce_idx, pair_idx, col + Int32(6)])
                        acc7 += weight * cutlass.Float32(partial_output[reduce_idx, pair_idx, col + Int32(7)])

            output[token, col] = acc0.to(cutlass.BFloat16)
            output[token, col + Int32(1)] = acc1.to(cutlass.BFloat16)
            output[token, col + Int32(2)] = acc2.to(cutlass.BFloat16)
            output[token, col + Int32(3)] = acc3.to(cutlass.BFloat16)
            output[token, col + Int32(4)] = acc4.to(cutlass.BFloat16)
            output[token, col + Int32(5)] = acc5.to(cutlass.BFloat16)
            output[token, col + Int32(6)] = acc6.to(cutlass.BFloat16)
            output[token, col + Int32(7)] = acc7.to(cutlass.BFloat16)
            idx += stride


__all__ = ["MoEPartialReduceKernel"]
