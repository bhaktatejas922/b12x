"""Opt-in DSv4 BF16 attention prologue fusion for SM120.

This patches ``MQALayer._forward_prepare`` to replace the two BF16 decode
GEMMs

    wq_a: [T, 4096] x [1024, 4096]^T
    wkv:  [T, 4096] x [512, 4096]^T

with the fused B12X prologue kernel.  The old decoder-level prenorm patch was
too broad and regressed serving.  This version is intentionally narrower:
only post-norm ``_forward_prepare`` is patched, and the default token buckets
exclude M32/M64 because the paired graph microbench shows those shapes lose.
"""

from __future__ import annotations

import logging
import os
import sys

import torch

from b12x.cute.sm120.prologue_bf16_fused import (
    apply_prologue_bf16_fused,
    build_prologue_bf16_state,
    has_prologue_bf16_state,
    is_eligible_layer,
)


logger = logging.getLogger(__name__)

_ENV_ENABLE = "B12X_PROLOGUE_BF16"
_ENV_DISABLE = "B12X_PROLOGUE_BF16_DISABLE"
_ENV_VERBOSE = "B12X_PROLOGUE_BF16_VERBOSE"
_ENV_TRACE = "B12X_PROLOGUE_BF16_TRACE"
_ENV_TOKENS = "B12X_PROLOGUE_BF16_TS"
_ENV_PREWARM = "B12X_PROLOGUE_BF16_PREWARM"

_DEFAULT_TOKEN_COUNTS = (1, 4, 5, 8, 16)
_LAYER_STATE_FAILED = "_b12x_prologue_bf16_state_failed"
_MODEL_PREWARMED = "_b12x_prologue_bf16_prewarmed"

_INSTALLED = False
_PREWARM_HOOK_INSTALLED = False
_INSTALL_COUNT = 0
_FIRE_COUNT = 0
_FALLBACK_COUNT = 0
_PREWARM_COUNT = 0


def _truthy(value: str | None) -> bool:
    return value in ("1", "true", "yes", "on")


def _gate_active() -> bool:
    if _truthy(os.environ.get(_ENV_DISABLE, "0")):
        return False
    return _truthy(os.environ.get(_ENV_ENABLE, "0"))


def _trace(message: str) -> None:
    if _truthy(os.environ.get(_ENV_TRACE, "0")) or _truthy(
        os.environ.get(_ENV_VERBOSE, "0")
    ):
        sys.stderr.write(f"[b12x prologue-bf16] {message}\n")


def _parse_token_counts() -> tuple[int, ...]:
    text = os.environ.get(_ENV_TOKENS, "")
    if not text.strip():
        return _DEFAULT_TOKEN_COUNTS
    out: list[int] = []
    for raw in text.split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            value = int(raw)
        except ValueError:
            continue
        if value > 0 and value not in out:
            out.append(value)
    return tuple(out) if out else _DEFAULT_TOKEN_COUNTS


def _iter_mqa_layers(model):
    inner_model = getattr(model, "model", model)
    layers = getattr(inner_model, "layers", None)
    if layers is None:
        return
    for layer in layers:
        if layer is None:
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            yield attn


def prewarm_dsv4_prologue_bf16_model(model) -> dict[str, int]:
    """Build per-layer state and compile launch buckets before CUDA graph capture."""
    global _INSTALL_COUNT
    global _PREWARM_COUNT

    if not _gate_active() or not _truthy(os.environ.get(_ENV_PREWARM, "1")):
        return {"layers": 0, "launches": 0}
    if getattr(model, _MODEL_PREWARMED, False):
        return {"layers": 0, "launches": 0}
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return {"layers": 0, "launches": 0}

    token_counts = _parse_token_counts()
    dummy_inputs: dict[tuple[torch.device, int], torch.Tensor] = {}
    layers = 0
    launches = 0
    for layer in _iter_mqa_layers(model) or ():
        if not is_eligible_layer(layer):
            continue
        state = build_prologue_bf16_state(
            layer,
            token_counts=token_counts,
            strict=False,
        )
        if state is None:
            continue
        if not hasattr(layer, "_b12x_prologue_bf16_counted"):
            setattr(layer, "_b12x_prologue_bf16_counted", True)
            _INSTALL_COUNT += 1
        layers += 1
        device = state.wq_a_weight.device
        for tokens in token_counts:
            key = (device, int(tokens))
            x = dummy_inputs.get(key)
            if x is None:
                x = torch.empty(
                    (int(tokens), 4096),
                    dtype=torch.bfloat16,
                    device=device,
                )
                dummy_inputs[key] = x
            apply_prologue_bf16_fused(state, x)
            launches += 1

    if launches:
        torch.cuda.synchronize()
    setattr(model, _MODEL_PREWARMED, True)
    _PREWARM_COUNT += launches
    _trace(
        f"prewarmed layers={layers} launches={launches} "
        f"T={list(token_counts)} total_prewarm={_PREWARM_COUNT}"
    )
    return {"layers": layers, "launches": launches}


def _install_cuda_graph_prewarm_hook() -> bool:
    global _PREWARM_HOOK_INSTALLED

    if _PREWARM_HOOK_INSTALLED:
        return True
    if not _truthy(os.environ.get(_ENV_PREWARM, "1")):
        return False
    try:
        from sglang.srt.model_executor import cuda_graph_runner
    except Exception as exc:  # pragma: no cover - import depends on SGLang env
        _trace(f"CudaGraphRunner import failed: {exc!r}")
        return False

    cls = getattr(cuda_graph_runner, "CudaGraphRunner", None)
    if cls is None:
        _trace("CudaGraphRunner missing")
        return False
    original = cls.__init__
    if getattr(original, "__b12x_prologue_bf16_prewarm_patched__", False):
        _PREWARM_HOOK_INSTALLED = True
        return True

    def _patched_cuda_graph_runner_init(self, model_runner, *args, **kwargs):
        try:
            model = getattr(model_runner, "model", None)
            if model is not None:
                prewarm_dsv4_prologue_bf16_model(model)
        except Exception as exc:  # noqa: BLE001
            logger.warning("B12X BF16 prologue prewarm failed: %s", exc)
            _trace(f"prewarm failed: {exc!r}")
        return original(self, model_runner, *args, **kwargs)

    _patched_cuda_graph_runner_init.__b12x_prologue_bf16_prewarm_patched__ = True  # type: ignore[attr-defined]
    _patched_cuda_graph_runner_init._b12x_original = original  # type: ignore[attr-defined]
    cls.__init__ = _patched_cuda_graph_runner_init
    _PREWARM_HOOK_INSTALLED = True
    _trace("CudaGraphRunner.__init__ prewarm hook patched")
    return True


def _build_patched_forward_prepare(original_method):
    try:
        from sglang.jit_kernel.deepseek_v4 import fused_rope, rmsnorm_self
        from sglang.srt.models.deepseek_v4 import (
            cp_all_gather_rerange_output,
            nsa_use_prefill_cp,
            rms_normalize_triton,
        )
    except Exception as exc:  # pragma: no cover - import depends on SGLang env
        logger.warning("B12X BF16 prologue patch unavailable: %s", exc)
        return None

    token_counts = _parse_token_counts()

    def _fallback(self, x, positions, forward_batch, attn_backend, q_out=None):
        global _FALLBACK_COUNT
        _FALLBACK_COUNT += 1
        return original_method(self, x, positions, forward_batch, attn_backend, q_out)

    def _ensure_state(layer):
        global _INSTALL_COUNT
        if has_prologue_bf16_state(layer):
            return getattr(layer, "_b12x_prologue_bf16_state")
        if getattr(layer, _LAYER_STATE_FAILED, False):
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        if not is_eligible_layer(layer):
            setattr(layer, _LAYER_STATE_FAILED, True)
            _trace(f"layer {getattr(layer, 'layer_id', '?')} ineligible")
            return None
        state = build_prologue_bf16_state(
            layer,
            token_counts=token_counts,
            strict=True,
        )
        if state is None:
            setattr(layer, _LAYER_STATE_FAILED, True)
            return None
        _INSTALL_COUNT += 1
        _trace(
            f"layer {getattr(layer, 'layer_id', '?')} state built "
            f"T={sorted(state.out_q_buffers)} installs={_INSTALL_COUNT}"
        )
        return state

    @torch._dynamo.disable
    def _patched_forward_prepare(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        attn_backend,
        q_out=None,
    ):
        if not _gate_active():
            return original_method(self, x, positions, forward_batch, attn_backend, q_out)

        # This patch targets decode.  CP prefill has extra KV rerange behavior
        # and should keep the original, already validated path.
        if getattr(self, "nsa_enable_prefill_cp", False) and nsa_use_prefill_cp(
            forward_batch
        ):
            return _fallback(self, x, positions, forward_batch, attn_backend, q_out)

        state = _ensure_state(self)
        if state is None:
            return _fallback(self, x, positions, forward_batch, attn_backend, q_out)

        tokens = int(x.shape[0])
        if tokens not in state.out_q_buffers:
            return _fallback(self, x, positions, forward_batch, attn_backend, q_out)

        q, kv = apply_prologue_bf16_fused(state, x)
        global _FIRE_COUNT
        _FIRE_COUNT += 1
        if _FIRE_COUNT <= 8 or _truthy(os.environ.get(_ENV_TRACE, "0")):
            _trace(
                f"layer {getattr(self, 'layer_id', '?')} fired "
                f"T={tokens} fires={_FIRE_COUNT}"
            )

        q = self.q_norm(q)
        q_lora = q
        q, _ = self.wq_b(q)
        q = q.view(-1, int(self.n_local_heads), int(self.head_dim))
        if getattr(self, "use_jit_norm", False):
            q = rmsnorm_self(q, self.eps)
        else:
            q = rms_normalize_triton(q, self.eps)

        kv = self.kv_norm(kv)
        fused_rope(
            q[..., -int(self.qk_rope_head_dim) :],
            kv[..., -int(self.qk_rope_head_dim) :].unsqueeze(1),
            self.freqs_cis,
            positions=positions,
        )

        if getattr(self, "nsa_enable_prefill_cp", False) and nsa_use_prefill_cp(
            forward_batch
        ):
            kv = cp_all_gather_rerange_output(
                kv.contiguous(),
                self.cp_size,
                forward_batch,
                torch.cuda.current_stream(),
            )

        if getattr(self, "overlap_store_cache", False):
            attn_backend.store_cache(
                layer_id=self.layer_id,
                swa_k=kv,
                forward_batch=forward_batch,
            )

        if getattr(self, "indexer", None) is not None:
            self.indexer(x=x, q_lora=q_lora, forward_batch=forward_batch)
        if getattr(self, "compressor", None) is not None:
            attn_backend.forward_core_compressor(
                x,
                forward_batch,
                self.layer_id,
                self.compressor,
            )

        if q_out is not None:
            q_out.copy_(q)
        return q, kv

    _patched_forward_prepare.__b12x_prologue_bf16_patched__ = True  # type: ignore[attr-defined]
    _patched_forward_prepare._b12x_original = original_method  # type: ignore[attr-defined]
    return _patched_forward_prepare


def apply_dsv4_prologue_bf16_patch() -> bool:
    """Install the opt-in class patch for DSv4 ``MQALayer._forward_prepare``."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if not _gate_active():
        _trace("gate inactive; skipping install")
        return False

    try:
        from sglang.srt.models import deepseek_v4
    except ImportError as exc:
        _trace(f"deepseek_v4 import failed: {exc!r}")
        return False

    mqa_layer = getattr(deepseek_v4, "MQALayer", None)
    if mqa_layer is None:
        _trace("MQALayer missing")
        return False

    original = mqa_layer._forward_prepare
    if getattr(original, "__b12x_prologue_bf16_patched__", False):
        _INSTALLED = True
        return True

    patched = _build_patched_forward_prepare(original)
    if patched is None:
        return False
    mqa_layer._b12x_original_forward_prepare_bf16 = original  # type: ignore[attr-defined]
    mqa_layer._forward_prepare = patched
    _INSTALLED = True
    _install_cuda_graph_prewarm_hook()
    _trace("MQALayer._forward_prepare patched")
    return True


def is_patch_applied() -> bool:
    return _INSTALLED


def get_prologue_bf16_counters() -> dict[str, int]:
    return {
        "installed_layers": int(_INSTALL_COUNT),
        "fires": int(_FIRE_COUNT),
        "fallbacks": int(_FALLBACK_COUNT),
        "prewarm_launches": int(_PREWARM_COUNT),
        "enabled": int(_gate_active()),
        "installed": int(_INSTALLED),
        "prewarm_hook_installed": int(_PREWARM_HOOK_INSTALLED),
    }


__all__ = [
    "apply_dsv4_prologue_bf16_patch",
    "get_prologue_bf16_counters",
    "is_patch_applied",
    "prewarm_dsv4_prologue_bf16_model",
]
