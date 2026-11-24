"""Grouped Ulysses all-to-all for HCU."""

from __future__ import annotations

import functools

import torch

from hcu_sglang.utils.detection import is_hcu


@functools.cache
def _use_grouped_a2a() -> bool:
    from sglang.multimodal_gen import envs

    return is_hcu() and envs.SGLANG_DIFFUSION_USP_A2A_GROUPED


def around_usp_all_to_all_single(original, x, role=None):
    if x.device.type != "cuda" or not _use_grouped_a2a():
        return original(x, role)

    import torch.distributed as dist
    from sglang.multimodal_gen.runtime.layers import usp

    ulysses_pg = usp.get_sp_group().ulysses_group
    assert ulysses_pg is not None, "Ulysses process group is not initialized."
    x_shape = x.shape
    x = x.flatten().contiguous()
    if role is None:
        output = torch.empty_like(x)
    else:
        output = usp._a2a_staging_buffer(role, x.shape, x.dtype, x.device)
    world_size = ulysses_pg.size()
    dist.all_to_all(
        list(output.view(world_size, -1).unbind(0)),
        list(x.view(world_size, -1).unbind(0)),
        group=ulysses_pg,
    )
    return output.reshape(x_shape)


def patch_diffusion_envs() -> None:
    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.envs import _lazy_bool

    if "SGLANG_DIFFUSION_USP_A2A_GROUPED" not in envs.environment_variables:
        envs.environment_variables["SGLANG_DIFFUSION_USP_A2A_GROUPED"] = _lazy_bool(
            "SGLANG_DIFFUSION_USP_A2A_GROUPED"
        )


def register_hooks(registry=None) -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        HookRegistry = registry

    patch_diffusion_envs()
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.usp._usp_all_to_all_single",
        around_usp_all_to_all_single,
        HookType.AROUND,
    )
