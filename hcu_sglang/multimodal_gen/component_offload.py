"""Pinned host parameter caching for component offload on HCU."""

from __future__ import annotations

from itertools import chain

from hcu_sglang.utils.detection import is_hcu


def after_component_offload_init(result, self):
    if is_hcu():
        self._host_params = {}
    return result


def _cache_host_params(self, module, name) -> None:
    host_params = getattr(self, "_host_params", None)
    if host_params is None or name in host_params:
        return
    from sglang.multimodal_gen.runtime.managers.memory_managers import (
        component_residency_strategies,
    )

    tensor = component_residency_strategies._module_reference_tensor(module)
    if tensor is None or tensor.device.type != "cpu":
        return
    cached = []
    for param in module.parameters():
        data = param.data
        if not data.is_pinned():
            try:
                data = data.pin_memory()
            except RuntimeError:
                pass
            param.data = data
        cached.append((param, data))
    host_params[name] = cached


def around_component_prepare_for_use(original, self, module, use, state):
    if is_hcu():
        _cache_host_params(self, module, use.component_name)
    return original(self, module, use, state)


def around_component_prefetch_for_use(original, self, module, use, state):
    if is_hcu():
        _cache_host_params(self, module, use.component_name)
    return original(self, module, use, state)


def around_component_finish_use(original, self, module, use, state):
    if not is_hcu():
        return original(self, module, use, state)
    self.wait_for_use(module, use, state)
    cached = getattr(self, "_host_params", {}).get(use.component_name)
    if cached is not None:
        for param, host in cached:
            param.data = host
    # Buffers and uncached params still take a synchronous module.to("cpu");
    # non_blocking offload of a ~60 GB module fails with hipErrorOutOfMemory
    # on HCU when device memory is near full.
    if any(
        tensor.device.type != "cpu"
        for tensor in chain(module.parameters(), module.buffers())
    ):
        module.to("cpu", non_blocking=False)
    self._ready_events.pop(use.component_name, None)


def register_hooks(registry=None) -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        HookRegistry = registry

    HookRegistry.register(
        "sglang.multimodal_gen.runtime.managers.memory_managers."
        "component_residency_strategies.ComponentOffloadStrategy.__init__",
        after_component_offload_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.managers.memory_managers."
        "component_residency_strategies.ComponentOffloadStrategy.prepare_for_use",
        around_component_prepare_for_use,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.managers.memory_managers."
        "component_residency_strategies.ComponentOffloadStrategy.prefetch_for_use",
        around_component_prefetch_for_use,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.managers.memory_managers."
        "component_residency_strategies.ComponentOffloadStrategy.finish_use",
        around_component_finish_use,
        HookType.AROUND,
    )
