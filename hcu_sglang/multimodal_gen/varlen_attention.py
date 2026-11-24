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

    cu_seqlens = cu_seqlens.to(device=query.device, dtype=torch.int32).contiguous()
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
