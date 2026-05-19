"""Prewarm DSv4 B12X MoE kernels before SGLang CUDA graph capture."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

logger = logging.getLogger(__name__)

_PATCHED = False


def _truthy(value: str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    return value.lower() not in {"", "0", "false", "no"}


def _backend_is_b12x(server_args: Any) -> bool:
    backend = getattr(server_args, "moe_runner_backend", None)
    if backend is None:
        backend = getattr(server_args, "moe_runner", None)
    if backend is None:
        return _truthy(os.environ.get("B12X_FP4_MOE"), default=False)
    return "b12x" in str(backend).lower()


def _model_is_dsv4(model_runner: Any) -> bool:
    model = getattr(model_runner, "model", None)
    if "deepseekv4" in type(model).__name__.lower():
        return True
    model_config = getattr(model_runner, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    model_type = str(getattr(hf_config, "model_type", "")).lower()
    architectures = [str(x).lower() for x in getattr(hf_config, "architectures", [])]
    return "deepseek_v4" in model_type or any("deepseekv4" in x for x in architectures)


def _graph_batch_sizes(server_args: Any) -> tuple[int, ...] | None:
    values: set[int] = set()
    raw = getattr(server_args, "cuda_graph_bs", None)
    if raw is not None:
        if isinstance(raw, str):
            values.update(
                int(item) for item in raw.replace(";", ",").split(",") if item.strip()
            )
        else:
            try:
                values.update(int(item) for item in raw)
            except TypeError:
                pass
    max_bs = _max_batch_size(server_args)
    if max_bs is not None:
        values.add(int(max_bs))
    return tuple(sorted(bs for bs in values if bs > 0)) or None


def _max_batch_size(server_args: Any) -> int | None:
    for name in ("cuda_graph_max_bs", "max_running_requests", "max_num_seqs"):
        value = getattr(server_args, name, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def _speculative_num_draft_tokens(server_args: Any) -> int:
    for name in ("speculative_num_draft_tokens", "speculative_num_steps"):
        value = getattr(server_args, name, None)
        if value is not None:
            try:
                return max(1, int(value))
            except (TypeError, ValueError):
                continue
    return 4


def _speculative_token_multipliers(server_args: Any) -> tuple[int, ...]:
    values = {1}
    for name in ("speculative_num_steps", "speculative_num_draft_tokens"):
        value = getattr(server_args, name, None)
        if value is not None:
            try:
                value_i = max(1, int(value))
                values.add(value_i)
                if name == "speculative_num_steps":
                    values.add(value_i + 1)
            except (TypeError, ValueError):
                continue
    return tuple(sorted(values))


def _iter_dsv4_b12x_moe_layers(model: Any):
    modules = getattr(model, "modules", None)
    if modules is None:
        return
    required = (
        "w13_input_scale_quant",
        "w13_weight",
        "w13_blockscale_swizzled",
        "g1_alphas",
        "w2_input_scale_quant",
        "w2_weight",
        "w2_blockscale_swizzled",
        "g2_alphas",
    )
    for module in modules():
        if all(hasattr(module, name) for name in required):
            yield module


def _layer_topk(layer: Any) -> int:
    for name in ("top_k", "num_experts_per_tok", "num_topk"):
        value = getattr(layer, name, None)
        if value is not None:
            try:
                return max(1, int(value))
            except (TypeError, ValueError):
                continue
    return 6


def _prewarm_graph_contract_moe(model_runner: Any, server_args: Any) -> dict[str, object]:
    if not _truthy(os.environ.get("B12X_DSV4_MOE_PREWARM_FULL"), default=True):
        return {"prewarmed": 0, "reason": "disabled", "specs": []}

    from b12x.integration.tp_moe import b12x_moe_fp4
    from sglang.srt.layers.quantization.modelopt_quant import _get_b12x_workspace_pool

    model = getattr(model_runner, "model", None)
    graph_bs = _graph_batch_sizes(server_args)
    if graph_bs is None:
        max_bs = _max_batch_size(server_args) or 32
        graph_bs = (1, 2, 4, 8, 16, 32, int(max_bs))
    multipliers = _speculative_token_multipliers(server_args)
    token_counts = tuple(
        sorted({max(1, int(bs) * int(mult)) for bs in graph_bs for mult in multipliers})
    )

    seen_shapes: set[tuple[object, ...]] = set()
    specs: list[dict[str, object]] = []
    for layer in _iter_dsv4_b12x_moe_layers(model):
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        device = w13.device
        k = int(w2.shape[1])
        weight_E = int(w13.shape[0])
        n = int(w2.shape[2]) * 2
        topk = _layer_topk(layer)
        shape_key = (device.type, device.index, w13.dtype, weight_E, k, n, topk)
        if shape_key in seen_shapes:
            continue
        seen_shapes.add(shape_key)

        workspace_pool = _get_b12x_workspace_pool(device)
        for m in token_counts:
            a = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
            topk_weights = torch.full(
                (m, topk),
                1.0 / float(topk),
                dtype=torch.float32,
                device=device,
            )
            base_ids = (torch.arange(m * topk, device=device) % weight_E).view(m, topk)
            for topk_dtype in (torch.int32, torch.int64):
                topk_ids = base_ids.to(topk_dtype)
                output = torch.empty_like(a)
                b12x_moe_fp4(
                    a=a,
                    a1_gscale=layer.w13_input_scale_quant,
                    w1_fp4=layer.w13_weight,
                    w1_blockscale=layer.w13_blockscale_swizzled,
                    w1_alphas=layer.g1_alphas,
                    a2_gscale=layer.w2_input_scale_quant,
                    w2_fp4=layer.w2_weight,
                    w2_blockscale=layer.w2_blockscale_swizzled,
                    w2_alphas=layer.g2_alphas,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    apply_router_weight_on_input=False,
                    workspace=workspace_pool,
                    output=output,
                    input_scales_are_reciprocal=True,
                    input_scales_static=True,
                    tp_size=int(getattr(layer, "moe_tp_size", 1)),
                    tp_rank=int(getattr(layer, "moe_tp_rank", 0)),
                    ep_size=int(getattr(layer, "moe_ep_size", 1)),
                    ep_rank=int(getattr(layer, "moe_ep_rank", 0)),
                )
                specs.append(
                    {
                        "tokens": int(m),
                        "topk_ids_dtype": str(topk_dtype),
                        "weight_E": weight_E,
                        "k": k,
                        "n": n,
                        "topk": topk,
                        "device": str(device),
                    }
                )
        torch.cuda.synchronize(device)

    return {"prewarmed": len(specs), "specs": specs}


def _prewarm(model_runner: Any) -> None:
    if not _truthy(os.environ.get("B12X_DSV4_MOE_PREWARM"), default=True):
        return
    server_args = getattr(model_runner, "server_args", None)
    if server_args is not None and not _backend_is_b12x(server_args):
        return
    if not _model_is_dsv4(model_runner):
        return

    from b12x.integration.tp_moe import prewarm_dsv4_dynamic_moe_kernels

    dynamic_result = prewarm_dsv4_dynamic_moe_kernels(
        graph_batch_sizes=_graph_batch_sizes(server_args),
        max_batch_size=_max_batch_size(server_args),
        speculative_num_draft_tokens=_speculative_num_draft_tokens(server_args),
        speculative_token_multipliers=_speculative_token_multipliers(server_args),
        topk_ids_dtypes=(torch.int32, torch.int64),
    )
    full_result = _prewarm_graph_contract_moe(model_runner, server_args)
    result = {
        "prewarmed": int(dynamic_result.get("prewarmed", 0))
        + int(full_result.get("prewarmed", 0)),
        "dynamic": dynamic_result,
        "full": full_result,
    }
    if result.get("prewarmed", 0):
        specs = dynamic_result.get("specs", [])
        macs = sorted({int(spec["mac"]) for spec in specs})
        logger.info(
            "b12x DSv4 MoE graph-contract prewarm complete before graph capture on cuda:%s "
            "variants=%s dynamic_variants=%s full_calls=%s macs=%s",
            torch.cuda.current_device(),
            result["prewarmed"],
            dynamic_result.get("prewarmed", 0),
            full_result.get("prewarmed", 0),
            macs,
        )


def apply_dsv4_moe_prewarm_patch() -> bool:
    global _PATCHED
    if _PATCHED:
        return True
    if not _truthy(os.environ.get("B12X_DSV4_MOE_PREWARM"), default=True):
        return False

    try:
        from sglang.srt.model_executor import cuda_graph_runner
    except Exception as exc:  # pragma: no cover - import depends on SGLang env
        logger.debug("B12X DSv4 MoE prewarm hook import failed: %r", exc)
        return False

    cls = getattr(cuda_graph_runner, "CudaGraphRunner", None)
    if cls is None:
        return False
    original = cls.__init__
    if getattr(original, "_b12x_dsv4_moe_prewarm_hook", False):
        _PATCHED = True
        return True

    def patched_cuda_graph_runner_init(self, model_runner, *args, **kwargs):
        try:
            _prewarm(model_runner)
        except Exception as exc:  # noqa: BLE001
            logger.warning("B12X DSv4 MoE prewarm failed: %s", exc)
            if _truthy(os.environ.get("B12X_DSV4_MOE_PREWARM_STRICT"), default=True):
                raise
        return original(self, model_runner, *args, **kwargs)

    patched_cuda_graph_runner_init._b12x_dsv4_moe_prewarm_hook = True  # type: ignore[attr-defined]
    patched_cuda_graph_runner_init._b12x_original = original  # type: ignore[attr-defined]
    cls.__init__ = patched_cuda_graph_runner_init
    _PATCHED = True
    return True
