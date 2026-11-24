"""Opt-in encode-only parallel tiling for the MiniMax-H3 VAE on HCU."""

from __future__ import annotations

import os

from hcu_sglang.utils.detection import is_hcu


def _parallel_encode_tiling() -> bool:
    return os.environ.get(
        "SGLANG_MINIMAX_H3_VAE_PARALLEL_ENCODE", "0"
    ).strip().lower() in ("1", "true", "yes", "on")


def after_video_vae_init(result, self, *args, **kwargs):
    if is_hcu():
        # Encode-only complete-tile parallelism (round-robin tiles over the
        # decode-parallel group, then all-gather); decode scheduling unchanged.
        self.parallel_encode_tiling = _parallel_encode_tiling()
    return result


def around_tiled_encode(original, self, x):
    if (
        is_hcu()
        and getattr(self, "parallel_encode_tiling", False)
        and not getattr(self, "parallel_tiling", False)
    ):
        self.parallel_tiling = True
        try:
            return original(self, x)
        finally:
            self.parallel_tiling = False
    return original(self, x)


def around_visual_encoding_forward(original, self, batch, server_args):
    vae = getattr(self, "video_vae", None)
    if (
        is_hcu()
        and vae is not None
        and getattr(vae, "parallel_encode_tiling", False)
        and not getattr(vae, "parallel_tiling", False)
    ):
        vae.parallel_tiling = True
        try:
            return original(self, batch, server_args)
        finally:
            vae.parallel_tiling = False
    return original(self, batch, server_args)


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
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae."
        "klvae.AutoencoderKL.tiled_encode",
        around_tiled_encode,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.pipelines_core.stages."
        "model_specific_stages.minimax_h3.stages.visual_encoding."
        "MiniMaxH3VisualEncodingStage._forward",
        around_visual_encoding_forward,
        HookType.AROUND,
    )
