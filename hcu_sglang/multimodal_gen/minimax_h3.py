"""MiniMax-H3 HCU backend selection and QK-Norm compatibility."""

from __future__ import annotations

import logging
from typing import Any, Callable

from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)

_fp8_attention_armed = False
_fp8_attention_backend_warned = False


def after_adjust_attention_backend(result: Any, server_args: Any) -> Any:
    if not is_hcu() or server_args.attention_backend != "fa":
        return result

    from sglang.multimodal_gen.runtime.server_args.server_args import Backend

    if (
        server_args.backend == Backend.DIFFUSERS
        or type(server_args.pipeline_config).__name__ != "MiniMaxH3PipelineConfig"
    ):
        return result

    defaults = {"text_encoder": "torch_sdpa", "transformer": "fa"}
    for component, backend in defaults.items():
        if component not in server_args.component_attention_backends:
            server_args.component_attention_backends[component] = backend
            logger.info(
                "Automatically set MiniMax-H3 HCU %s attention backend to %s",
                component,
                backend,
            )
    return result


def around_apply_qk_norm(
    original: Callable[..., Any], q, k, q_norm, k_norm, head_dim: int
):
    if not is_hcu():
        return original(q, k, q_norm, k_norm, head_dim)
    return q_norm(q), k_norm(k)


def after_post_load_weights(result: Any, model: Any) -> Any:
    if is_hcu():
        model._resolve_attention_backend_once()
    return result


def around_apply_rope_qk(original, q, k, cos_sin_cache, positions):
    if not is_hcu() or not q.is_cuda:
        return original(q, k, cos_sin_cache, positions)
    import torch
    rotary = getattr(torch.ops.sgl_kernel, "minimax_h3_rotary_embedding", None)
    if rotary is None:
        raise RuntimeError(
            "MiniMax-H3 on HCU requires its dedicated RoPE operator; "
            "rebuild sglang-kernel with setup_hip.py"
        )
    rotary(positions, q.view(q.shape[0], -1), k.view(k.shape[0], -1),
           q.shape[-1], cos_sin_cache, True)
    return q, k


def patch_diffusion_envs() -> None:
    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.envs import _lazy_bool

    if "SGLANG_MINIMAX_H3_FP8_ATTENTION" not in envs.environment_variables:
        envs.environment_variables["SGLANG_MINIMAX_H3_FP8_ATTENTION"] = _lazy_bool(
            "SGLANG_MINIMAX_H3_FP8_ATTENTION"
        )


def is_fp8_attention_armed() -> bool:
    return _fp8_attention_armed


def around_minimax_h3_attention_core(
    original: Callable[..., Any],
    attention: Any,
    q: Any,
    k: Any,
    v: Any,
    *,
    cu_seqlens: Any,
    cu_seqlens_host: Any,
    max_seqlen: Any,
    ulysses_active: Any,
    subblock_sparse_query_block_mask: Any = None,
    ring_active: bool = False,
    gate_compress: Any = None,
):
    kwargs = dict(
        cu_seqlens=cu_seqlens,
        cu_seqlens_host=cu_seqlens_host,
        max_seqlen=max_seqlen,
        ulysses_active=ulysses_active,
        subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
        ring_active=ring_active,
        gate_compress=gate_compress,
    )
    if not is_hcu() or ring_active:
        return original(attention, q, k, v, **kwargs)

    # Optional fp8 (e4m3) attention: SGLANG_MINIMAX_H3_FP8_ATTENTION=1
    # quantizes Q/K/V right before the varlen kernel and hands the
    # per-tensor descale factors to flash_attn_varlen_func. Ring attention
    # keeps bf16 (LSE partial merging is not exercised in fp8).
    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    backend_enum = getattr(attention, "_attention_backend_enum", None)
    use_fp8_attention = envs.SGLANG_MINIMAX_H3_FP8_ATTENTION and backend_enum in (
        AttentionBackendEnum.FA,
        AttentionBackendEnum.FA2,
    )
    if (
        envs.SGLANG_MINIMAX_H3_FP8_ATTENTION
        and not use_fp8_attention
        and backend_enum is not None
        and backend_enum is not AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
    ):
        global _fp8_attention_backend_warned
        if not _fp8_attention_backend_warned:
            _fp8_attention_backend_warned = True
            logger.warning(
                "SGLANG_MINIMAX_H3_FP8_ATTENTION=1 is set but the resolved "
                "attention backend (%s) does not accept fp8 QKV; keeping "
                "attention in bf16.",
                backend_enum,
            )
    if not use_fp8_attention:
        return original(attention, q, k, v, **kwargs)
    global _fp8_attention_armed
    _fp8_attention_armed = True
    try:
        return original(attention, q, k, v, **kwargs)
    finally:
        _fp8_attention_armed = False


def around_minimax_h3_attention_init(
    original: Callable[..., Any], module: Any, arch: Any, *args: Any, **kwargs: Any
):
    result = original(module, arch, *args, **kwargs)
    if is_hcu():
        import torch
        from sglang.kernels.ops.diffusion.rope.qknorm_rope_jit import (
            can_use_fused_inplace_qknorm_rope,
        )

        module._use_fused_qknorm_rope = can_use_fused_inplace_qknorm_rope(
            arch.attention_head_dim,
            6 * arch.rope_inv_freq_len,
            True,
            torch.bfloat16,
            cache_dtype=torch.bfloat16,
            round_norm_before_rope=True,
        )
    return result


def register_hooks(registry=None) -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        HookRegistry = registry

    patch_diffusion_envs()
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3._apply_rope_qk",
        around_apply_rope_qk,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.server_args.server_args."
        "ServerArgs._adjust_attention_backend",
        after_adjust_attention_backend,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3._apply_qk_norm",
        around_apply_qk_norm,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
        "MiniMaxH3DiTModel.post_load_weights",
        after_post_load_weights,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
        "_minimax_h3_attention_core_bcg",
        around_minimax_h3_attention_core,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
        "MiniMaxH3Attention.__init__",
        around_minimax_h3_attention_init,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
        "_minimax_h3_attention_core_impl",
        around_minimax_h3_attention_core,
        HookType.AROUND,
    )
