"""ReLU2 wrappers for the activation-specialized fused MoE backends."""

from __future__ import annotations

from typing import Tuple

from b12x.moe.fused.dynamic import MoEDynamicKernelBackend
from b12x.moe.fused.micro import MoEMicroKernelBackend
from b12x.moe.fused.static import MoEStaticKernelBackend


class MoEMicroKernelRelu2(MoEMicroKernelBackend):
    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        output_tile_count_n: int,
        *,
        fast_math: bool = False,
        share_input_across_experts: bool = False,
        share_expert_scales: bool = False,
        single_token: bool = False,
        dynamic_down_scale: bool = False,
    ):
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            output_tile_count_n,
            fast_math=fast_math,
            activation="relu2",
            share_input_across_experts=share_input_across_experts,
            share_expert_scales=share_expert_scales,
            single_token=single_token,
            dynamic_down_scale=dynamic_down_scale,
        )

    @classmethod
    def is_supported(
        cls,
        m: int,
        k: int,
        n: int,
        num_topk: int,
        weight_E: int,
    ) -> bool:
        return super().is_supported(m, k, n, num_topk, weight_E)


class MoEStaticKernelRelu2(MoEStaticKernelBackend):
    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        output_tile_count_n: int,
        *,
        exact_mma_m_tiles: bool = False,
        force_share_gated_smem: bool = False,
        fast_math: bool = False,
        mma_register_requirement: int | None = None,
        single_token: bool = False,
        share_input_across_experts: bool = False,
        share_expert_scales: bool = False,
        dynamic_down_scale: bool = False,
        vectorized_scatter: bool = False,
        vectorized_scatter_width16: bool = False,
        assume_hot_routes: bool = False,
        deterministic_reduce: bool = False,
        skip_fc2: bool = False,
        skip_activation_quant: bool = False,
        skip_fc1: bool = False,
        skip_up_fc1: bool = False,
        scatter_last_slice_only: bool = False,
        export_activation: bool = False,
    ):
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            output_tile_count_n,
            exact_mma_m_tiles=exact_mma_m_tiles,
            force_share_gated_smem=force_share_gated_smem,
            fast_math=fast_math,
            activation="relu2",
            mma_register_requirement=mma_register_requirement,
            single_token=single_token,
            share_input_across_experts=share_input_across_experts,
            share_expert_scales=share_expert_scales,
            dynamic_down_scale=dynamic_down_scale,
            vectorized_scatter=vectorized_scatter,
            vectorized_scatter_width16=vectorized_scatter_width16,
            assume_hot_routes=assume_hot_routes,
            deterministic_reduce=deterministic_reduce,
            skip_fc2=skip_fc2,
            skip_activation_quant=skip_activation_quant,
            skip_fc1=skip_fc1,
            skip_up_fc1=skip_up_fc1,
            scatter_last_slice_only=scatter_last_slice_only,
            export_activation=export_activation,
        )


class MoEDynamicKernelRelu2(MoEDynamicKernelBackend):
    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        *,
        fast_math: bool = False,
        dynamic_down_scale: bool = False,
        share_input_across_experts: bool = False,
        full_tile_publish: bool = False,
    ):
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            fast_math=fast_math,
            activation="relu2",
            dynamic_down_scale=dynamic_down_scale,
            share_input_across_experts=share_input_across_experts,
            full_tile_publish=full_tile_publish,
        )


__all__ = [
    "MoEDynamicKernelRelu2",
    "MoEMicroKernelRelu2",
    "MoEStaticKernelRelu2",
]
