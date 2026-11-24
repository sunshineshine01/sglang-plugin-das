"""Opt-in BF16 autocast for MiniMax-H3 VAE encode on HCU."""

from __future__ import annotations

import os

import torch

from hcu_sglang.utils.detection import is_hcu


def _use_bf16_encode() -> bool:
    return os.environ.get(
        "SGLANG_MINIMAX_H3_VAE_ENCODE_BF16", "0"
    ).strip().lower() in ("1", "true", "yes", "on")


def after_video_vae_init(result, self, *args, **kwargs):
    if is_hcu():
        # Run the CNN encoder under BF16 autocast (weights stay fp32; GroupNorm
        # and the posterior stay fp32). ``use_`` prefix keys the VAE cache.
        self.use_bf16_encode = _use_bf16_encode()
    return result


def around_video_vae_encode(original, self, x):
    if (
        is_hcu()
        and getattr(self, "use_bf16_encode", False)
        and x.is_cuda
    ):
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            return original(self, x).float()
    return original(self, x)


def register_hooks(registry=None) -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        HookRegistry = registry

    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3."
        "MiniMaxH3VideoVAE.__init__",
        after_video_vae_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3."
        "MiniMaxH3VideoVAE.encode",
        around_video_vae_encode,
        HookType.AROUND,
    )
