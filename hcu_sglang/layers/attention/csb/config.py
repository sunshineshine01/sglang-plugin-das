# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python configuration and hardware gating for CSB sparse attention."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping, Optional

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _get_env(env: Optional[Mapping[str, str]], *names: str) -> Optional[str]:
    source = os.environ if env is None else env
    for name in names:
        raw = source.get(name)
        if raw is not None and raw.strip() != "":
            return raw.strip()
    return None


def _parse_bool(raw: str, name: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise ValueError(
        f"{name}={raw!r}: expected boolean ('1'/'0', 'true'/'false', 'yes'/'no', 'on'/'off')"
    )


def _env_bool(
    env: Optional[Mapping[str, str]], default: bool, *names: str
) -> bool:
    raw = _get_env(env, *names)
    if raw is None:
        return default
    return _parse_bool(raw, names[0])


def _env_int(
    env: Optional[Mapping[str, str]], default: int, *names: str
) -> int:
    raw = _get_env(env, *names)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{names[0]}={raw!r}: expected integer") from exc


def _env_opt_int(
    env: Optional[Mapping[str, str]], *names: str
) -> Optional[int]:
    raw = _get_env(env, *names)
    if raw is None:
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"{names[0]}={raw!r}: expected positive integer") from exc
    if val <= 0:
        raise ValueError(f"{names[0]}={val}: must be > 0 when set")
    return val


def _env_float(
    env: Optional[Mapping[str, str]], default: float, *names: str
) -> float:
    raw = _get_env(env, *names)
    if raw is None:
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{names[0]}={raw!r}: expected float") from exc
    if not math.isfinite(val):
        raise ValueError(f"{names[0]}={raw!r}: expected finite float")
    return val


def is_csb_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """Return True only when explicitly opted in via HCU_CSB_ENABLE or CSB_ENABLED."""
    return _env_bool(env, False, "HCU_CSB_ENABLE", "CSB_ENABLED")


def is_bw1000_gfx936_arch(arch_name: Optional[str]) -> bool:
    """Return True if the reported GCN/HCU architecture string identifies BW1000 (gfx936)."""
    if not arch_name:
        return False
    base = str(arch_name).split(":", 1)[0].strip().lower()
    return base == "gfx936"


def is_bw1101_gfx938_arch(arch_name: Optional[str]) -> bool:
    """Return True if the reported GCN/HCU architecture string identifies BW1101 (gfx938)."""
    if not arch_name:
        return False
    base = str(arch_name).split(":", 1)[0].strip().lower()
    return base == "gfx938"


@dataclass(frozen=True)
class CSBConfig:
    """Environment-driven CSB sparse attention configuration."""

    enabled: bool = False
    mode: str = "prefill_hybrid"
    min_prefill_len: int = 49152
    num_clusters: int = 128
    topk_divisor: int = 16
    target_tokens_override: Optional[int] = None
    temperature: float = 0.1
    beta: float = 0.25
    prefill_chunk_size: int = 8192
    dense_prefix_x: int = 4
    block_size: int = 64
    max_suffix_tokens: int = 4096
    routing_keys: str = "pre"
    kv_dtype: str = "fp8_e5m2"
    use_fp8_prefill: str = "auto"
    sink_tokens: int = 0
    kmeans_iters: int = 4
    kmeans_sample_size: int = 8192
    decode_splits: int = 64
    decode_block_n: int = 32
    decode_suffix_splits: int = 4
    decode_tile: int = 16
    g_union: int = 32
    cuda_graph: bool = True
    graph_max_tokens: Optional[int] = None
    debug: bool = False

    @property
    def engage_above_tokens(self) -> int:
        return self.min_prefill_len

    @property
    def budget_divisor(self) -> int:
        return self.topk_divisor

    @property
    def q_chunk(self) -> int:
        return self.prefill_chunk_size

    @property
    def page_size(self) -> int:
        return self.block_size

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "CSBConfig":
        enabled = is_csb_enabled(env)

        mode = (_get_env(env, "CSB_MODE") or "prefill_hybrid").lower()
        if mode not in ("full_graph", "prefill_hybrid"):
            raise ValueError(
                f"CSB_MODE={mode!r}: expected 'prefill_hybrid' or 'full_graph'"
            )

        min_prefill_len = _env_int(
            env, 49152, "CSB_MIN_PREFILL_LEN", "CSB_ENGAGE_ABOVE_TOKENS"
        )
        if min_prefill_len < 1:
            raise ValueError(
                f"CSB_MIN_PREFILL_LEN={min_prefill_len}: must be >= 1"
            )

        num_clusters = _env_int(env, 128, "CSB_NUM_CLUSTERS")
        if num_clusters <= 0 or num_clusters % 32 != 0:
            raise ValueError(
                f"CSB_NUM_CLUSTERS={num_clusters}: must be a positive multiple of 32"
            )

        topk_divisor = _env_int(
            env, 16, "CSB_TOPK_DIVISOR", "CSB_BUDGET_DIVISOR"
        )
        if topk_divisor < 1:
            raise ValueError(f"CSB_TOPK_DIVISOR={topk_divisor}: must be >= 1")

        target_tokens_override = _env_opt_int(env, "CSB_TARGET_TOKENS")

        temperature = _env_float(env, 0.1, "CSB_TEMPERATURE")
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(
                f"CSB_TEMPERATURE={temperature}: must be finite and > 0"
            )

        beta = _env_float(env, 0.25, "CSB_BETA")
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError(f"CSB_BETA={beta}: must be finite and >= 0")

        prefill_chunk_size = _env_int(
            env, 8192, "CSB_PREFILL_CHUNK_SIZE", "CSB_Q_CHUNK"
        )
        if prefill_chunk_size < 64:
            raise ValueError(
                f"CSB_PREFILL_CHUNK_SIZE={prefill_chunk_size}: must be >= 64"
            )

        dense_prefix_x = _env_int(env, 4, "CSB_DENSE_PREFIX_X")
        if dense_prefix_x < 0:
            raise ValueError(
                f"CSB_DENSE_PREFIX_X={dense_prefix_x}: must be >= 0"
            )

        block_size = _env_int(env, 64, "CSB_BLOCK_SIZE", "CSB_PAGE_SIZE")
        if block_size <= 0 or block_size % 64 != 0:
            raise ValueError(
                f"CSB_BLOCK_SIZE={block_size}: HCU paged FA requires a positive multiple of 64"
            )

        max_suffix_tokens = _env_int(env, 4096, "CSB_MAX_SUFFIX_TOKENS")
        if max_suffix_tokens < 64:
            raise ValueError(
                f"CSB_MAX_SUFFIX_TOKENS={max_suffix_tokens}: must be >= 64"
            )

        routing_keys = (_get_env(env, "CSB_ROUTING_KEYS") or "pre").lower()
        if routing_keys not in ("pre", "post"):
            raise ValueError(
                f"CSB_ROUTING_KEYS={routing_keys!r}: expected 'pre' or 'post'"
            )

        kv_dtype = (_get_env(env, "CSB_KV_DTYPE") or "fp8_e5m2").lower()
        if kv_dtype not in ("fp8_e5m2", "bf16"):
            raise ValueError(
                f"CSB_KV_DTYPE={kv_dtype!r}: expected 'fp8_e5m2' or 'bf16'"
            )

        raw_fp8_prefill = (
            _get_env(env, "CSB_USE_FP8_PREFILL", "CSB_PREFILL_FP8") or "auto"
        ).lower()
        if raw_fp8_prefill == "auto":
            use_fp8_prefill = "auto"
        elif raw_fp8_prefill in _TRUTHY:
            use_fp8_prefill = "1"
        elif raw_fp8_prefill in _FALSY:
            use_fp8_prefill = "0"
        else:
            raise ValueError(
                f"CSB_USE_FP8_PREFILL={raw_fp8_prefill!r}: expected 'auto', '1', or '0'"
            )

        sink_tokens = _env_int(env, 0, "CSB_SINK_TOKENS")
        if sink_tokens < 0:
            raise ValueError(f"CSB_SINK_TOKENS={sink_tokens}: must be >= 0")

        kmeans_iters = _env_int(env, 4, "CSB_KMEANS_ITERS")
        if kmeans_iters < 1:
            raise ValueError(f"CSB_KMEANS_ITERS={kmeans_iters}: must be >= 1")

        kmeans_sample_size = _env_int(env, 8192, "CSB_KMEANS_SAMPLE_SIZE")
        if kmeans_sample_size < 256:
            raise ValueError(
                f"CSB_KMEANS_SAMPLE_SIZE={kmeans_sample_size}: must be >= 256"
            )

        decode_splits = _env_int(env, 64, "CSB_DECODE_SPLITS")
        if decode_splits < 1:
            raise ValueError(
                f"CSB_DECODE_SPLITS={decode_splits}: must be >= 1"
            )

        decode_block_n = _env_int(env, 32, "CSB_DECODE_BLOCK_N")
        if decode_block_n < 16 or (decode_block_n & (decode_block_n - 1)) != 0:
            raise ValueError(
                f"CSB_DECODE_BLOCK_N={decode_block_n}: must be a power of 2 >= 16"
            )

        decode_suffix_splits = _env_int(env, 4, "CSB_DECODE_SUFFIX_SPLITS")
        if decode_suffix_splits < 1:
            raise ValueError(
                f"CSB_DECODE_SUFFIX_SPLITS={decode_suffix_splits}: must be >= 1"
            )

        decode_tile = _env_int(env, 16, "CSB_DECODE_TILE")
        if decode_tile < 1:
            raise ValueError(f"CSB_DECODE_TILE={decode_tile}: must be >= 1")

        g_union = _env_int(env, 32, "CSB_G_UNION")
        if g_union < 1:
            raise ValueError(f"CSB_G_UNION={g_union}: must be >= 1")

        return cls(
            enabled=enabled,
            mode=mode,
            min_prefill_len=min_prefill_len,
            num_clusters=num_clusters,
            topk_divisor=topk_divisor,
            target_tokens_override=target_tokens_override,
            temperature=temperature,
            beta=beta,
            prefill_chunk_size=prefill_chunk_size,
            dense_prefix_x=dense_prefix_x,
            block_size=block_size,
            max_suffix_tokens=max_suffix_tokens,
            routing_keys=routing_keys,
            kv_dtype=kv_dtype,
            use_fp8_prefill=use_fp8_prefill,
            sink_tokens=sink_tokens,
            kmeans_iters=kmeans_iters,
            kmeans_sample_size=kmeans_sample_size,
            decode_splits=decode_splits,
            decode_block_n=decode_block_n,
            decode_suffix_splits=decode_suffix_splits,
            decode_tile=decode_tile,
            g_union=g_union,
            cuda_graph=_env_bool(env, True, "CSB_CUDA_GRAPH"),
            graph_max_tokens=_env_opt_int(env, "CSB_GRAPH_MAX_TOKENS"),
            debug=_env_bool(env, False, "CSB_DEBUG"),
        )

    def effective_graph_max_tokens(self, num_kv_heads: int) -> int:
        if self.graph_max_tokens is not None:
            raw = self.graph_max_tokens
        else:
            raw = 141312 if num_kv_heads >= 2 else 272384
        return ((raw + 255) // 256) * 256

    def target_tokens_for(self, prompt_len: int) -> int:
        if self.target_tokens_override is not None:
            return min(prompt_len, self.target_tokens_override)
        return min(prompt_len, max(256, prompt_len // self.topk_divisor))

    def summary(self) -> str:
        budget_str = (
            f"K={self.target_tokens_override}"
            if self.target_tokens_override is not None
            else f"K=L/{self.topk_divisor}"
        )
        return (
            f"enabled={self.enabled}, mode={self.mode}, cuda_graph={self.cuda_graph}, "
            f"kv_dtype={self.kv_dtype}, fp8_prefill={self.use_fp8_prefill}, "
            f"min_prefill_len={self.min_prefill_len}, C={self.num_clusters}, "
            f"{budget_str}, T={self.temperature}, beta={self.beta}, "
            f"q_chunk={self.prefill_chunk_size}, dense_pfx_x={self.dense_prefix_x}, "
            f"block_size={self.block_size}, routing={self.routing_keys}, "
            f"sink={self.sink_tokens}, dec_splits={self.decode_splits}, "
            f"dec_bn={self.decode_block_n}"
        )
