"""Prewarm DSv4 B12X dynamic MoE kernels before SGLang CUDA graph capture."""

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
    raw = getattr(server_args, "cuda_graph_bs", None)
    if raw is None:
        return None
    if isinstance(raw, str):
        return tuple(int(item) for item in raw.replace(";", ",").split(",") if item.strip())
    try:
        return tuple(int(item) for item in raw)
    except TypeError:
        return None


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


def _prewarm(model_runner: Any) -> None:
    if not _truthy(os.environ.get("B12X_DSV4_MOE_PREWARM"), default=True):
        return
    server_args = getattr(model_runner, "server_args", None)
    if server_args is not None and not _backend_is_b12x(server_args):
        return
    if not _model_is_dsv4(model_runner):
        return

    from b12x.integration.tp_moe import prewarm_dsv4_dynamic_moe_kernels

    result = prewarm_dsv4_dynamic_moe_kernels(
        graph_batch_sizes=_graph_batch_sizes(server_args),
        max_batch_size=_max_batch_size(server_args),
        speculative_num_draft_tokens=_speculative_num_draft_tokens(server_args),
        topk_ids_dtypes=(torch.int32,),
    )
    if result.get("prewarmed", 0):
        specs = result.get("specs", [])
        macs = sorted({int(spec["mac"]) for spec in specs})
        logger.info(
            "b12x DSv4 dynamic MoE prewarm complete before graph capture on cuda:%s "
            "variants=%s macs=%s",
            torch.cuda.current_device(),
            result["prewarmed"],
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
            logger.warning("B12X DSv4 dynamic MoE prewarm failed: %s", exc)
        return original(self, model_runner, *args, **kwargs)

    patched_cuda_graph_runner_init._b12x_dsv4_moe_prewarm_hook = True  # type: ignore[attr-defined]
    patched_cuda_graph_runner_init._b12x_original = original  # type: ignore[attr-defined]
    cls.__init__ = patched_cuda_graph_runner_init
    _PATCHED = True
    return True

