"""Varlen flash-attention behavior for HCU."""

from __future__ import annotations

import torch

from hcu_sglang.utils.detection import is_hcu


def around_fa2_forward_varlen(
    original,
    self,
    query,
    key,
    value,
    *,
    cu_seqlens,
    max_seqlen,
    cu_seqlens_host=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
):
    if not is_hcu():
        return original(
            self,
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
        )

    from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn_2

    if q_descale is None and k_descale is None and v_descale is None:
        from hcu_sglang.multimodal_gen import minimax_h3, minimax_h3_quant

        if minimax_h3.is_fp8_attention_armed():
            (
                query,
                key,
                value,
                q_descale,
                k_descale,
                v_descale,
            ) = minimax_h3_quant._quantize_varlen_qkv_fp8(
                query, key, value, cu_seqlens
            )
    cu_seqlens = cu_seqlens.to(device=query.device, dtype=torch.int32).contiguous()
    # Descale factors are only forwarded for fp8 inputs; flash-attn builds
    # without fp8 support do not accept these kwargs.
    descale_kwargs = (
        {}
        if q_descale is None and k_descale is None and v_descale is None
        else {
            "q_descale": q_descale,
            "k_descale": k_descale,
            "v_descale": v_descale,
        }
    )
    output = flash_attn_2.flash_attn_varlen_func_interface(
        query,
        key,
        value,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p=self.dropout_p,
        softmax_scale=self.softmax_scale,
        causal=self.causal,
        **descale_kwargs,
    )
    return output[0] if isinstance(output, tuple) else output


def register_hooks(registry=None) -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        HookRegistry = registry

    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.attention.backends."
        "flash_attn_2.FlashAttention2Impl.forward_varlen",
        around_fa2_forward_varlen,
        HookType.AROUND,
    )
