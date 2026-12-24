# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Cross-platform CSB (Coarse Semantic Blocks) sparse prefill attention for HCU."""

from __future__ import annotations

from hcu_sglang.layers.attention.csb.config import (
    CSBConfig,
    is_bw1000_gfx936_arch,
    is_bw1101_gfx938_arch,
    is_csb_enabled,
)

__all__ = [
    "CSBConfig",
    "is_bw1000_gfx936_arch",
    "is_bw1101_gfx938_arch",
    "is_csb_enabled",
    "register_hooks",
]


def register_hooks() -> bool:
    """Register opt-in CSB hooks when enabled by environment.

    Returns False with zero GPU/SGLang imports and zero monkey-patching when
    CSB is disabled (the default).
    """
    if not is_csb_enabled():
        return False

    from hcu_sglang.layers.attention.csb import qwen3_5

    return qwen3_5.register_hooks()
