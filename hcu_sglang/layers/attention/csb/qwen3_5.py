# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 / Qwen3.6 / Qwen3.8 HookRegistry integration for CSB sparse attention."""

from __future__ import annotations

import logging
from typing import Any

from hcu_sglang.layers.attention.csb.config import CSBConfig, is_csb_enabled

logger = logging.getLogger(__name__)

_REGISTERED = False

_QWEN3_5_MODEL_TARGETS = (
    "sglang.srt.models.qwen3_5.Qwen3_5MoeForConditionalGeneration.__init__",
    "sglang.srt.models.qwen3_5.Qwen3_5ForConditionalGeneration.__init__",
    "sglang.srt.models.qwen3_5.Qwen3_5MoeForCausalLM.__init__",
    "sglang.srt.models.qwen3_5.Qwen3_5ForCausalLM.__init__",
)


def _attach_csb_to_qwen3_5_model(model: Any):
    """Attach per-layer CSB runtimes to all Qwen3_5AttentionDecoderLayer modules."""
    import torch
    from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer

    from hcu_sglang.layers.attention.csb.runtime import (
        CSBLayerRuntime,
        CSBSharedResources,
        ensure_csb_runtime_ready,
    )

    inner_model = getattr(model, "model", None)
    if inner_model is None:
        lang_model = getattr(model, "language_model", None)
        inner_model = getattr(lang_model, "model", None)
    if inner_model is None:
        logger.debug("[hcu_sglang.csb] Deferring attach until language_model.model is constructed.")
        return []

    if getattr(inner_model, "_csb_attached", False):
        return getattr(inner_model, "_csb_runtimes", [])

    layers = getattr(inner_model, "layers", None)
    if layers is None:
        logger.debug("[hcu_sglang.csb] Inner model has no layers yet; deferring CSB attach.")
        return []

    cfg = CSBConfig.from_env()
    if not cfg.enabled:
        return []

    ensure_csb_runtime_ready(cfg)
    shared = CSBSharedResources(cfg)
    runtimes: list[CSBLayerRuntime] = []

    for layer in layers:
        if isinstance(layer, Qwen3_5AttentionDecoderLayer):
            rotary_dim = int(
                getattr(getattr(layer, "rotary_emb", None), "rotary_dim", layer.head_dim)
            )
            rt = CSBLayerRuntime(
                layer_id=layer.layer_id,
                num_heads=layer.num_heads,
                num_kv_heads=layer.num_kv_heads,
                head_dim=layer.head_dim,
                scaling=layer.scaling,
                rotary_dim=rotary_dim,
                config=cfg,
                shared=shared,
            )
            rt.attach(layer)
            runtimes.append(rt)

    inner_model._csb_attached = True
    inner_model._csb_config = cfg
    inner_model._csb_runtimes = runtimes
    model._csb_config = cfg
    model._csb_runtimes = runtimes

    if runtimes and cfg.mode == "full_graph" and not cfg.cuda_graph:
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            ForwardMode,
        )

        def _pre_extend_evict_hook(_module, args, kwargs):
            fb = kwargs.get("forward_batch")
            if fb is None:
                for arg in args:
                    if isinstance(arg, ForwardBatch):
                        fb = arg
                        break
            if fb is None or fb.forward_mode != ForwardMode.EXTEND:
                return
            rids = getattr(fb, "rids", None)
            freed_any = False
            for rt in runtimes:
                st = rt.state
                if st is None:
                    continue
                if rids is None or st.rid is None or st.rid not in rids:
                    rt.clear_state()
                    freed_any = True
            if freed_any:
                torch.cuda.empty_cache()

        inner_model.register_forward_pre_hook(_pre_extend_evict_hook, with_kwargs=True)

    arena_bytes = sum(
        rt.arena.bytes_allocated() for rt in runtimes if rt.arena is not None
    )
    arena_info = (
        f", static_arena={arena_bytes / (1024**3):.2f} GiB "
        f"(max_packed={runtimes[0].arena.max_packed_len})"
        if arena_bytes > 0
        else ""
    )
    logger.info(
        "[hcu_sglang.csb] Attached to %d Full-Attention layers (%s%s)",
        len(runtimes),
        cfg.summary(),
        arena_info,
    )
    return runtimes


def after_qwen3_5_init(result, model, *args, **kwargs):
    if not is_csb_enabled():
        return result
    if kwargs.get("is_nextn") or getattr(model, "is_nextn", False):
        return result
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return result
    _attach_csb_to_qwen3_5_model(model)
    return result


def register_hooks() -> bool:
    """Register Qwen3.5/3.6/3.8 AFTER __init__ hooks when CSB is opted in."""
    global _REGISTERED
    if not is_csb_enabled():
        return False
    if _REGISTERED:
        return True

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target in _QWEN3_5_MODEL_TARGETS:
        HookRegistry.register(target, after_qwen3_5_init, HookType.AFTER)

    _REGISTERED = True
    logger.info("[hcu_sglang.csb] Registered CSB sparse attention hooks for Qwen3.5 family")
    return True
