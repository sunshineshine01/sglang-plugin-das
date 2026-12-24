# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Per-layer CSB (Coarse Semantic Blocks) sparse attention runtime for SGLang on HCU.

Zero-invasive, attention-only integration:
- Attaches strictly to `Qwen3_5AttentionDecoderLayer` Full-Attention instances via
  `HookRegistry` (`HookType.AFTER`) without modifying SGLang, `hcu_adapter`,
  Linear, MoE, Dense MLP, or GDN layers.
- Default mode (`CSB_MODE=prefill_hybrid`): accelerates long-context prefill
  (`L >= CSB_MIN_PREFILL_LEN`) with zero resident arena memory, writes KV directly
  into SGLang's native KV pool, and routes all short-context and decode steps
  through native Dense FA3 / HIP Graph / MTP.
- Optional mode (`CSB_MODE=full_graph`): pre-allocates a per-layer static GPU
  arena for single-request HIP-Graph-captured sparse decode.
- When `HCU_CSB_ENABLE` / `CSB_ENABLED` is unset or `0`: registers no hooks and
  leaves native Dense FA3 completely untouched.
"""

from __future__ import annotations

import inspect
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch

from hcu_sglang.layers.attention.csb.config import (
    CSBConfig,
    is_bw1101_gfx938_arch,
)
from hcu_sglang.layers.attention.csb.fa_shim import (
    configure_hcu_triton_env,
    hcu_fused_decode_run,
    hcu_fused_decode_run_graph,
)

logger = logging.getLogger(__name__)

_IS_GFX938_CACHE: Optional[bool] = None


def _is_gfx938() -> bool:
    global _IS_GFX938_CACHE
    if _IS_GFX938_CACHE is None:
        try:
            arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
            _IS_GFX938_CACHE = is_bw1101_gfx938_arch(arch)
        except Exception:
            _IS_GFX938_CACHE = False
    return _IS_GFX938_CACHE


def _should_use_fp8_prefill(kv_pool=None, cfg: Optional[CSBConfig] = None) -> bool:
    env = (
        cfg.use_fp8_prefill
        if cfg is not None
        else (os.environ.get("CSB_USE_FP8_PREFILL") or os.environ.get("CSB_PREFILL_FP8") or "auto")
    ).strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    # auto: enable FP8 E4M3 prefill on BW1100 (gfx938) when KV pool is float8_e4m3fn
    # (exact match to Native SGLang fa3's is_nmz_fp8 path)
    if not _is_gfx938():
        return False
    if kv_pool is None:
        return True
    return getattr(kv_pool, "dtype", None) == torch.float8_e4m3fn


def _resolve_kv_pool(forward_batch):
    if forward_batch is None:
        return None
    kv_pool = getattr(forward_batch, "token_to_kv_pool", None)
    if kv_pool is None:
        from sglang.srt.model_executor.forward_context import get_attn_backend
        kv_pool = get_attn_backend().token_to_kv_pool
    return kv_pool


_KV_POOL_SCALE_SUPPORT: dict[type, tuple[bool, bool]] = {}


def _write_kv_buffer(kv_pool, attn_layer, loc, k_t, v_t) -> None:
    pool_cls = type(kv_pool)
    support = _KV_POOL_SCALE_SUPPORT.get(pool_cls)
    if support is None:
        try:
            params = inspect.signature(kv_pool.set_kv_buffer).parameters
            support = ("k_scale" in params, "v_scale" in params)
        except (TypeError, ValueError):
            support = (False, False)
        _KV_POOL_SCALE_SUPPORT[pool_cls] = support
    kwargs: dict[str, Any] = {}
    if support[0]:
        kwargs["k_scale"] = getattr(attn_layer, "k_scale", None)
    if support[1]:
        kwargs["v_scale"] = getattr(attn_layer, "v_scale", None)
    kv_pool.set_kv_buffer(attn_layer, loc, k_t, v_t, **kwargs)

_UPSTREAM_INITIALIZED = False


def ensure_csb_runtime_ready(cfg: Optional[CSBConfig] = None) -> None:
    """Configure HCU-safe env defaults and install runtime compatibility shims."""
    global _UPSTREAM_INITIALIZED
    del cfg
    if _UPSTREAM_INITIALIZED:
        return

    os.environ.setdefault("TRITON_MOVE_LOAD_TOFRONT_DOT", "0")
    os.environ.setdefault("SEMBLO_FLAT_DET_KIND", "matmul")
    os.environ.setdefault("SEMBLO_ROUTING_NORMALIZE", "whole")
    os.environ.setdefault("SEMBLO_PAGE_CEIL", "1")
    os.environ.setdefault("SEMBLO_KV_OUTER_FUSED_LOCAL", "1")

    configure_hcu_triton_env()
    _UPSTREAM_INITIALIZED = True


ensure_csb_upstream_ready = ensure_csb_runtime_ready


class CSBSharedResources:
    """Shared scratch workspace reused sequentially across all CSB layers."""

    def __init__(self, config: CSBConfig) -> None:
        self.config = config
        self._decode_ws_cache: dict[tuple, Any] = {}

    def get_decode_workspace(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        num_clusters: int,
        device: torch.device,
    ):
        key = (
            str(device),
            num_q_heads,
            num_kv_heads,
            head_dim,
            num_clusters,
            self.config.decode_splits,
            self.config.decode_suffix_splits,
        )
        ws = self._decode_ws_cache.get(key)
        if ws is None:
            ensure_csb_upstream_ready()
            from hcu_sglang.layers.attention.csb._semblo.fused_decode import FusedDecodeWorkspace

            ws = FusedDecodeWorkspace(
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                num_clusters=num_clusters,
                index_dim=head_dim,
                num_splits=self.config.decode_splits,
                suffix_splits=self.config.decode_suffix_splits,
                device=device,
            )
            self._decode_ws_cache[key] = ws
        return ws


class CSBStaticArena:
    """Fixed-address GPU arena enabling 100% HIP-Graph-captured bs=1 CSB decode."""

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        num_clusters: int,
        max_packed_len: int,
        bs_suf: int,
        max_suffix_tokens: int,
        decode_tile: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        kv_dtype: torch.dtype = torch.float8_e5m2,
    ) -> None:
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_clusters = num_clusters
        self.max_packed_len = max_packed_len
        self.bs_suf = bs_suf
        self.max_suffix_tokens = max_suffix_tokens
        self.kv_dtype = kv_dtype
        self.n_suf_blks = (max_suffix_tokens + bs_suf + bs_suf - 1) // bs_suf
        self.max_tiles = (max_suffix_tokens + decode_tile - 1) // decode_tile
        # Fixed suffix block table covers full 256K+ context (only ~17 KB!)
        self.max_table_blks = (max(262144, max_packed_len) // bs_suf) + self.n_suf_blks + 16

        self.packed_kv = torch.zeros(
            (2, max_packed_len, num_kv_heads, head_dim), device=device, dtype=kv_dtype
        )
        self.posting = torch.zeros(
            (num_kv_heads, max_packed_len), device=device, dtype=torch.int32
        )
        self.codebooks = torch.zeros(
            (num_kv_heads, 2, num_clusters, head_dim // 2), device=device, dtype=dtype
        )
        self.sizes = torch.zeros(
            (num_kv_heads, num_clusters), device=device, dtype=torch.int32
        )
        self.indptr = torch.zeros(
            (num_kv_heads, num_clusters + 1), device=device, dtype=torch.int32
        )
        self.suffix_kv = torch.zeros(
            (2, self.n_suf_blks, bs_suf, num_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        self.suffix_table = torch.zeros(
            (1, self.max_table_blks), device=device, dtype=torch.int32
        )
        self.suf_arange = torch.arange(self.n_suf_blks, device=device, dtype=torch.int32)

        # Dynamic GPU scalars read directly inside captured HIP Graph kernels
        self.pos32 = torch.ones((1,), device=device, dtype=torch.int32)
        self.plen32 = torch.ones((1,), device=device, dtype=torch.int32)
        self.target_tokens32 = torch.ones((1,), device=device, dtype=torch.int32)
        self.sink32 = torch.zeros((1,), device=device, dtype=torch.int32)

        # Static per-step decode scratch buffers (zero dynamic allocations inside graph)
        self.q_pre_buf = torch.zeros((1, num_q_heads, head_dim), device=device, dtype=dtype)
        self.v_tmp_buf = torch.zeros((num_kv_heads, head_dim), device=device, dtype=dtype)
        self.out_dec = torch.empty((num_q_heads, head_dim), device=device, dtype=dtype)

        # Valid dummy 1-token prompt state so HIP Graph capture runs cleanly before any EXTEND
        self.sizes[:, 0] = 1
        self.indptr[:, 1:] = 1

    def update_suffix_table_for_prompt(self, prompt_len: int) -> None:
        blk0 = prompt_len // self.bs_suf
        if blk0 + self.n_suf_blks > self.max_table_blks:
            raise RuntimeError(
                f"CSBStaticArena suffix_table overflow: prompt_len={prompt_len}, "
                f"blk0+n_suf_blks={blk0 + self.n_suf_blks} > {self.max_table_blks}"
            )
        self.suffix_table.zero_()
        self.suffix_table[0, blk0 : blk0 + self.n_suf_blks].copy_(self.suf_arange)

    def populate_dense_1cluster(
        self,
        k_post: torch.Tensor,  # [L, Hkv, D] bf16
        v_post: torch.Tensor,  # [L, Hkv, D] bf16
        prompt_len: int,
    ) -> None:
        """Write prompt KV into static arena in 1-cluster exact-dense mode (<0.1 ms)."""
        if prompt_len > self.max_packed_len:
            raise RuntimeError(
                f"Prompt L={prompt_len} exceeds CSB_GRAPH_MAX_TOKENS={self.max_packed_len}. "
                f"Increase CSB_GRAPH_MAX_TOKENS or disable CSB_CUDA_GRAPH."
            )
        L = prompt_len
        self.packed_kv[0, :L].copy_(k_post)
        self.packed_kv[1, :L].copy_(v_post)
        ar = torch.arange(L, device=self.posting.device, dtype=torch.int32)
        self.posting[:, :L].copy_(ar.unsqueeze(0).expand(self.num_kv_heads, -1))
        self.codebooks.zero_()
        self.sizes.zero_()
        self.sizes[:, 0] = L
        self.indptr.zero_()
        self.indptr[:, 1:] = L
        self.update_suffix_table_for_prompt(L)
        self.plen32.fill_(L)
        self.target_tokens32.fill_(L)
        self.sink32.fill_(0)

    def bytes_allocated(self) -> int:
        tensors = (
            self.packed_kv,
            self.posting,
            self.codebooks,
            self.sizes,
            self.indptr,
            self.suffix_kv,
            self.suffix_table,
            self.suf_arange,
            self.pos32,
            self.plen32,
            self.target_tokens32,
            self.sink32,
            self.q_pre_buf,
            self.v_tmp_buf,
            self.out_dec,
        )
        return sum(t.numel() * t.element_size() for t in tensors)


@dataclass
class CSBRequestState:
    """Per-layer GPU index & suffix KV buffer for eager (CSB_CUDA_GRAPH=0) mode."""

    rid: Optional[str]
    req_pool_idx: int
    prompt_len: int
    target_tokens: int
    codebooks: torch.Tensor      # [Hkv, 2, C, D//2] bf16
    posting: torch.Tensor        # [Hkv, W] int32
    indptr: torch.Tensor         # [Hkv, C+1] int32
    sizes: torch.Tensor          # [Hkv, C] int32
    packed_kv: torch.Tensor      # [2, W, Hkv, D] bf16
    suffix_kv: torch.Tensor      # [2, n_blks, bs_suf, Hkv, D] bf16
    suffix_table: torch.Tensor   # [1, prompt_blk_start + n_blks] int32
    plen32: torch.Tensor         # [1] int32
    bs_suf: int
    prompt_blk_start: int
    n_suffix_blks: int
    max_suffix_tokens: int
    decode_steps: int = 0

    def grow_suffix(self, min_tokens: int) -> None:
        """Double suffix KV capacity in place when generation exceeds max_suffix_tokens."""
        new_max = self.max_suffix_tokens
        while new_max < min_tokens:
            new_max *= 2
        rem = self.prompt_len % self.bs_suf
        new_n_blks = (new_max + rem + self.bs_suf - 1) // self.bs_suf
        device = self.suffix_kv.device
        dtype = self.suffix_kv.dtype
        _, old_n_blks, bs_suf, hkv, d = self.suffix_kv.shape

        new_suffix_kv = torch.zeros(
            (2, new_n_blks, bs_suf, hkv, d), device=device, dtype=dtype
        )
        new_suffix_kv[:, :old_n_blks].copy_(self.suffix_kv)

        new_table = torch.zeros(
            (1, self.prompt_blk_start + new_n_blks), device=device, dtype=torch.int32
        )
        new_table[
            0, self.prompt_blk_start : self.prompt_blk_start + new_n_blks
        ] = torch.arange(new_n_blks, device=device, dtype=torch.int32)

        self.suffix_kv = new_suffix_kv
        self.suffix_table = new_table
        self.n_suffix_blks = new_n_blks
        self.max_suffix_tokens = new_max


def _compute_prefix_sizes(
    orig_bucket: torch.Tensor, pos_end_exclusive: int, num_clusters: int
) -> torch.Tensor:
    hkv = orig_bucket.shape[0]
    device = orig_bucket.device
    if pos_end_exclusive <= 0:
        return torch.zeros((hkv, num_clusters), dtype=torch.int32, device=device)
    ob = orig_bucket[:, :pos_end_exclusive].long()
    head_off = (torch.arange(hkv, device=device) * num_clusters)[:, None]
    flat = (ob + head_off).reshape(-1)
    return torch.bincount(flat, minlength=hkv * num_clusters).view(hkv, num_clusters).to(
        torch.int32
    )


class CSBLayerRuntime:
    """Manages CSB prefill/decode routing and HIP Graph static arena for one Full-Attention layer."""

    def __init__(
        self,
        *,
        layer_id: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        scaling: float,
        rotary_dim: int,
        config: CSBConfig,
        shared: CSBSharedResources,
    ) -> None:
        self.layer_id = layer_id
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = scaling
        self.rotary_dim = rotary_dim
        self.config = config
        self.shared = shared

        self.arena: Optional[CSBStaticArena] = None
        self._graph_ws: Any = None
        self.state: Optional[CSBRequestState] = None

        # Transient per-call context set only during an active CSB call
        self._call_ctx: Optional[tuple] = None
        self._pre_rope: Any = None
        self._attn_layer = None
        self._orig_self_attention = None
        self._orig_rotary_forward = None
        self._orig_attn_forward = None

    def clear_state(self) -> None:
        if self.state is not None:
            self.state = None

    def attach(self, layer) -> None:
        """Attach non-invasively to a Qwen3_5AttentionDecoderLayer instance."""
        self._attn_layer = layer.attn
        self._orig_self_attention = layer.self_attention
        self._orig_rotary_forward = layer.rotary_emb.forward
        self._orig_attn_forward = layer.attn.forward
        self._rotary_emb = layer.rotary_emb
        # Pin a strong reference to the initial cos_sin_cache tensor before decode
        # CUDA graph capture. SGLang 1.0.0's RotaryEmbedding.forward_cuda reassigns
        # `self.cos_sin_cache = self.cos_sin_cache.to(query.device, dtype=query.dtype)`
        # on the first non-fused rotary call; without pinning + restoring it, the
        # original fp32 buffer whose raw pointer was baked into decode CUDA graphs
        # gets freed on any HIPCachingAllocator flush, causing a KFD VMFault.
        self._pinned_cos_sin_cache = getattr(layer.rotary_emb, "cos_sin_cache", None)

        # Pre-allocate static HIP Graph arena ONLY in full_graph mode (BEFORE init_memory_pool).
        # In prefill_hybrid mode, zero persistent CSB GPU memory is allocated!
        cfg = self.config
        if cfg.enabled and cfg.mode == "full_graph" and cfg.cuda_graph:
            q_w = getattr(getattr(layer, "q_norm", None), "weight", None)
            device = q_w.device if q_w is not None else torch.device("cuda")
            dtype = q_w.dtype if (q_w is not None and q_w.dtype in (torch.bfloat16, torch.float16)) else torch.bfloat16
            kv_dtype = torch.float8_e5m2 if cfg.kv_dtype == "fp8_e5m2" else dtype
            max_packed = cfg.effective_graph_max_tokens(self.num_kv_heads)
            self.arena = CSBStaticArena(
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                num_clusters=cfg.num_clusters,
                max_packed_len=max_packed,
                bs_suf=cfg.page_size,
                max_suffix_tokens=cfg.max_suffix_tokens,
                decode_tile=cfg.decode_tile,
                device=device,
                dtype=dtype,
                kv_dtype=kv_dtype,
            )
            self._graph_ws = self.shared.get_decode_workspace(
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                num_clusters=cfg.num_clusters,
                device=device,
            )

        rt = self

        def wrapped_self_attention(positions, hidden_states, forward_batch):
            return rt._dispatch_self_attention(positions, hidden_states, forward_batch)

        def wrapped_rotary_forward(positions, query, key, *args, **kwargs):
            return rt._intercept_rotary(positions, query, key, *args, **kwargs)

        def wrapped_attn_forward(q, k, v, forward_batch, *args, **kwargs):
            return rt._intercept_attn(q, k, v, forward_batch, *args, **kwargs)

        orig_cuda_fused = getattr(layer, "forward_prepare_cuda_fused", None)
        prep_with_rotary = getattr(layer, "forward_prepare_fused_gate", None) or getattr(
            layer, "forward_prepare_native", None
        )
        if orig_cuda_fused is not None and prep_with_rotary is not None:
            def wrapped_prepare_cuda_fused(*args, **kwargs):
                if rt._call_ctx is not None and rt.config.routing_keys == "pre":
                    return prep_with_rotary(*args, **kwargs)
                return orig_cuda_fused(*args, **kwargs)

            layer.forward_prepare_cuda_fused = wrapped_prepare_cuda_fused

        layer.self_attention = wrapped_self_attention
        layer.rotary_emb.forward = wrapped_rotary_forward
        layer.attn.forward = wrapped_attn_forward
        layer._csb_runtime = self

    def _first_sparse_chunk_start(self, prompt_len: int, target_tokens: int) -> int:
        cap = self.config.dense_prefix_x * target_tokens
        q_chunk = self.config.q_chunk
        start = 0
        while start < prompt_len and start <= cap:
            start += q_chunk
        return start

    def _invalidate_if_overlapping(self, forward_batch) -> None:
        if self.state is None:
            return
        rids = getattr(forward_batch, "rids", None)
        if rids is not None and self.state.rid is not None:
            if self.state.rid in rids:
                self.clear_state()
                return
        req_pool = getattr(forward_batch, "req_pool_indices", None)
        if req_pool is not None and req_pool.numel() > 0:
            try:
                if int(self.state.req_pool_idx) in req_pool.tolist():
                    self.clear_state()
            except Exception:
                self.clear_state()

    def _dispatch_self_attention(self, positions, hidden_states, forward_batch):
        cfg = self.config
        if not cfg.enabled or forward_batch is None:
            return self._orig_self_attention(positions, hidden_states, forward_batch)

        mode = forward_batch.forward_mode
        if mode.is_idle():
            return self._orig_self_attention(positions, hidden_states, forward_batch)

        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        # =====================================================================
        # UNIFIED MULTI-CONCURRENCY MODE: CSB_MODE=prefill_hybrid
        # - DECODE (any bs=1..32, multi-BS HIP Graph): 100% native bypass!
        # - EXTEND < engage_above (e.g. 30K x Cmax=38): 100% native bypass!
        # - EXTEND >= engage_above (64K/128K, bs=1, prefix=0): CSB kv_outer
        #   Prefill + write (k_post, v_post) into SGLang's native FP8 KV pool
        #   + immediately free transient CSB tensors!
        # =====================================================================
        if cfg.mode == "prefill_hybrid":
            if (
                mode != ForwardMode.EXTEND
                or int(hidden_states.shape[0]) < cfg.engage_above_tokens
            ):
                return self._orig_self_attention(positions, hidden_states, forward_batch)

            bs = int(forward_batch.batch_size)
            prefix_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
            extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
            if (
                bs >= 1
                and prefix_lens is not None
                and extend_lens is not None
                and len(prefix_lens) == bs
                and len(extend_lens) == bs
                and all(int(pl) == 0 for pl in prefix_lens)
            ):
                ext_ints = [int(el) for el in extend_lens]
                if (
                    sum(ext_ints) == int(hidden_states.shape[0])
                    and any(el >= cfg.engage_above_tokens for el in ext_ints)
                ):
                    rids = getattr(forward_batch, "rids", None)
                    if bs == 1:
                        rid = str(rids[0]) if (rids and len(rids) == 1) else None
                        self._call_ctx = (
                            "PREFILL_HYBRID",
                            positions,
                            forward_batch,
                            ext_ints[0],
                            rid,
                        )
                    else:
                        self._call_ctx = (
                            "PREFILL_HYBRID_BATCH",
                            positions,
                            forward_batch,
                            ext_ints,
                            rids,
                        )
                    self._pre_rope = None
                    try:
                        return self._orig_self_attention(
                            positions, hidden_states, forward_batch
                        )
                    finally:
                        self._call_ctx = None
                        self._pre_rope = None

            return self._orig_self_attention(positions, hidden_states, forward_batch)

        # =====================================================================
        # FAST PATH: Static-Arena Full-Graph Decode (ZERO sync, ZERO alloc!)
        # =====================================================================
        if mode == ForwardMode.DECODE:
            if (
                self.arena is not None
                and int(forward_batch.batch_size) == 1
                and int(hidden_states.shape[0]) == 1
            ):
                self._call_ctx = ("DECODE_GRAPH", positions, forward_batch, 1, None)
                try:
                    return self._orig_self_attention(
                        positions, hidden_states, forward_batch
                    )
                finally:
                    self._call_ctx = None

            # Eager CSB decode path (CSB_CUDA_GRAPH=0)
            st = self.state
            if st is not None and int(forward_batch.batch_size) == 1:
                rids = getattr(forward_batch, "rids", None)
                matched = False
                if rids is not None and len(rids) == 1 and st.rid is not None:
                    matched = str(rids[0]) == st.rid
                else:
                    req_pool = getattr(forward_batch, "req_pool_indices", None)
                    if req_pool is not None and req_pool.numel() == 1:
                        matched = int(req_pool[0].item()) == st.req_pool_idx

                if matched and int(hidden_states.shape[0]) == 1:
                    self._call_ctx = ("DECODE", positions, forward_batch, 1, st.rid)
                    self._pre_rope = None
                    try:
                        return self._orig_self_attention(
                            positions, hidden_states, forward_batch
                        )
                    finally:
                        self._call_ctx = None
                        self._pre_rope = None

            return self._orig_self_attention(positions, hidden_states, forward_batch)

        # =====================================================================
        # PREFILL (EXTEND) PATH (Always eager, outside HIP Graph)
        # =====================================================================
        if mode == ForwardMode.EXTEND:
            bs = int(forward_batch.batch_size)
            prefix_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
            extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
            rids = getattr(forward_batch, "rids", None)

            if (
                bs == 1
                and prefix_lens is not None
                and extend_lens is not None
                and len(prefix_lens) == 1
                and len(extend_lens) == 1
                and int(prefix_lens[0]) == 0
            ):
                prompt_len = int(extend_lens[0])
                num_tokens = int(hidden_states.shape[0])
                if num_tokens == prompt_len:
                    rid = str(rids[0]) if (rids and len(rids) == 1) else None
                    if prompt_len >= cfg.engage_above_tokens:
                        self.clear_state()
                        self._call_ctx = (
                            "PREFILL",
                            positions,
                            forward_batch,
                            prompt_len,
                            rid,
                        )
                        self._pre_rope = None
                        try:
                            return self._orig_self_attention(
                                positions, hidden_states, forward_batch
                            )
                        finally:
                            self._call_ctx = None
                            self._pre_rope = None
                    elif self.arena is not None:
                        # Short prompt with HIP Graph enabled: fast native Dense FA3 prefill
                        # + 1-cluster exact-dense arena populate (<0.1 ms) so captured HIP
                        # Graph decode executes exact dense attention seamlessly!
                        self._call_ctx = (
                            "PREFILL_DENSE_ARENA",
                            positions,
                            forward_batch,
                            prompt_len,
                            rid,
                        )
                        try:
                            return self._orig_self_attention(
                                positions, hidden_states, forward_batch
                            )
                        finally:
                            self._call_ctx = None

            self._invalidate_if_overlapping(forward_batch)
            return self._orig_self_attention(positions, hidden_states, forward_batch)

        # Any other mode (MIXED, TARGET_VERIFY, etc.)
        self._invalidate_if_overlapping(forward_batch)
        return self._orig_self_attention(positions, hidden_states, forward_batch)

    def _call_orig_rotary_safe(self, positions, query, key, *args, **kwargs):
        rot = getattr(self, "_rotary_emb", None)
        orig_cache = getattr(rot, "cos_sin_cache", None) if rot is not None else None
        if orig_cache is not None and getattr(self, "_pinned_cos_sin_cache", None) is None:
            self._pinned_cos_sin_cache = orig_cache
        try:
            return self._orig_rotary_forward(positions, query, key, *args, **kwargs)
        finally:
            if (
                rot is not None
                and orig_cache is not None
                and getattr(rot, "cos_sin_cache", None) is not orig_cache
            ):
                rot.cos_sin_cache = orig_cache

    def _intercept_rotary(self, positions, query, key, *args, **kwargs):
        ctx = self._call_ctx
        if ctx is None:
            return self._call_orig_rotary_safe(positions, query, key, *args, **kwargs)

        kind = ctx[0]
        if kind == "DECODE_GRAPH":
            if self.config.routing_keys == "pre":
                self.arena.q_pre_buf.copy_(
                    query.view(1, self.num_heads, self.head_dim)
                )
            return self._call_orig_rotary_safe(positions, query, key, *args, **kwargs)

        if kind == "PREFILL_DENSE_ARENA":
            # 1-cluster exact-dense mode needs no pre-RoPE routing keys
            return self._call_orig_rotary_safe(positions, query, key, *args, **kwargs)

        if self.config.routing_keys == "pre":
            if kind in ("PREFILL", "PREFILL_HYBRID"):
                prompt_len = ctx[3]
                target_tokens = self.config.target_tokens_for(prompt_len)
                sparse_start = self._first_sparse_chunk_start(prompt_len, target_tokens)

                k_pre = key.detach().view(prompt_len, self.num_kv_heads, self.head_dim).clone()

                q_pre_saved = None
                if sparse_start < prompt_len:
                    q_view = query.detach().view(prompt_len, self.num_heads, self.head_dim)
                    if 0 < self.rotary_dim < self.head_dim:
                        q_pre_saved = q_view[sparse_start:, :, : self.rotary_dim].clone()
                    else:
                        q_pre_saved = q_view[sparse_start:].clone()

                self._pre_rope = (k_pre, q_pre_saved, sparse_start)
            elif kind == "PREFILL_HYBRID_BATCH":
                ext_ints = ctx[3]
                total_tok = sum(ext_ints)
                k_all = key.detach().view(total_tok, self.num_kv_heads, self.head_dim)
                q_all = query.detach().view(total_tok, self.num_heads, self.head_dim)
                saved_list = []
                off = 0
                for L_i in ext_ints:
                    if L_i >= self.config.engage_above_tokens:
                        t_i = self.config.target_tokens_for(L_i)
                        ss_i = self._first_sparse_chunk_start(L_i, t_i)
                        k_pre_i = k_all[off : off + L_i].clone()
                        q_pre_i = None
                        if ss_i < L_i:
                            qv_i = q_all[off : off + L_i]
                            if 0 < self.rotary_dim < self.head_dim:
                                q_pre_i = qv_i[ss_i:, :, : self.rotary_dim].clone()
                            else:
                                q_pre_i = qv_i[ss_i:].clone()
                        saved_list.append((k_pre_i, q_pre_i, ss_i))
                    else:
                        saved_list.append(None)
                    off += L_i
                self._pre_rope = saved_list
            elif kind == "DECODE":
                self._pre_rope = (
                    query.detach().view(1, self.num_heads, self.head_dim).clone()
                )

        return self._call_orig_rotary_safe(positions, query, key, *args, **kwargs)

    def _intercept_attn(self, q, k, v, forward_batch, *args, **kwargs):
        ctx = self._call_ctx
        if ctx is None:
            return self._orig_attn_forward(q, k, v, forward_batch, *args, **kwargs)

        kind = ctx[0]
        if kind == "DECODE_GRAPH":
            _, positions, _, _, _ = ctx
            return self._run_csb_decode_graph(q, k, v, positions)
        if kind == "PREFILL_DENSE_ARENA":
            _, _, _, prompt_len, rid = ctx
            k_post = k.view(prompt_len, self.num_kv_heads, self.head_dim)
            v_post = v.reshape(prompt_len, self.num_kv_heads, self.head_dim)
            self.arena.populate_dense_1cluster(k_post, v_post, prompt_len)
            if self.config.debug:
                logger.info(
                    "[hcu_sglang.csb] layer=%d PREFILL_DENSE_ARENA L=%d rid=%s",
                    self.layer_id,
                    prompt_len,
                    rid,
                )
            return self._orig_attn_forward(q, k, v, forward_batch, *args, **kwargs)
        if kind == "PREFILL_HYBRID":
            _, _, _, prompt_len, rid = ctx
            if self.layer_id == 3 and os.environ.get("CSB_LOG_ENGAGE") == "1":
                logger.info("[CSB-ENGAGE] layer=3 bs=1 lens=[%d]", prompt_len)
            return self._run_csb_prefill(
                q, k, v, forward_batch, prompt_len, rid, hybrid_kv_write=True
            )
        if kind == "PREFILL_HYBRID_BATCH":
            _, _, _, ext_ints, rids = ctx
            if self.layer_id == 3 and os.environ.get("CSB_LOG_ENGAGE") == "1":
                logger.info("[CSB-ENGAGE] layer=3 bs=%d lens=%s", len(ext_ints), ext_ints)
            pre_list = self._pre_rope if isinstance(self._pre_rope, list) else [None] * len(ext_ints)
            self._pre_rope = None
            out_total = torch.empty_like(q)
            out_cache_loc = forward_batch.out_cache_loc
            kv_pool = _resolve_kv_pool(forward_batch)
            use_fp8_short = _should_use_fp8_prefill(kv_pool, self.config)
            off = 0
            for i, L_i in enumerate(ext_ints):
                qi = q[off : off + L_i]
                ki = k[off : off + L_i]
                vi = v[off : off + L_i]
                loc_i = out_cache_loc[off : off + L_i]
                rid_i = str(rids[i]) if (rids and i < len(rids)) else None
                if L_i >= self.config.engage_above_tokens:
                    self._pre_rope = pre_list[i]
                    pre_list[i] = None
                    out_total[off : off + L_i] = self._run_csb_prefill(
                        qi, ki, vi, forward_batch, L_i, rid_i,
                        hybrid_kv_write=True, out_cache_loc_override=loc_i,
                    )
                else:
                    from flash_attn import flash_attn_varlen_func
                    q_v = qi.view(L_i, self.num_heads, self.head_dim)
                    k_v = ki.view(L_i, self.num_kv_heads, self.head_dim).contiguous()
                    v_v = vi.reshape(L_i, self.num_kv_heads, self.head_dim).contiguous()
                    cu = torch.tensor([0, L_i], device=q.device, dtype=torch.int32)
                    if use_fp8_short:
                        q_fa = q_v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                        k_fa = k_v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                        v_fa = v_v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                        o_i = flash_attn_varlen_func(
                            q_fa, k_fa, v_fa, cu, cu, L_i, L_i,
                            softmax_scale=self.scaling, causal=True,
                        )
                        if kv_pool is not None:
                            _write_kv_buffer(kv_pool, self._attn_layer, loc_i, k_fa, v_fa)
                    else:
                        o_i = flash_attn_varlen_func(
                            q_v, k_v, v_v, cu, cu, L_i, L_i,
                            softmax_scale=self.scaling, causal=True,
                        )
                        if kv_pool is not None:
                            _write_kv_buffer(kv_pool, self._attn_layer, loc_i, k_v, v_v)
                    out_total[off : off + L_i] = o_i.view(L_i, self.num_heads * self.head_dim)
                off += L_i
            return out_total
        if kind == "PREFILL":
            _, _, _, prompt_len, rid = ctx
            return self._run_csb_prefill(
                q, k, v, forward_batch, prompt_len, rid, hybrid_kv_write=False
            )
        if kind == "DECODE":
            _, positions, _, _, _ = ctx
            return self._run_csb_decode(q, k, v, positions, forward_batch)
        return self._orig_attn_forward(q, k, v, forward_batch, *args, **kwargs)

    def _build_index_and_pack(
        self,
        k_route: torch.Tensor,  # [L, Hkv, D] bf16
        k_post: torch.Tensor,   # [L, Hkv, D] bf16
        v_post: torch.Tensor,   # [L, Hkv, D] bf16
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Build spherical k-means flat index on k_route and pack post-RoPE (k_post, v_post).

        When static `self.arena` is enabled, gathers directly into `self.arena.packed_kv`
        and updates `posting`, `codebooks`, `sizes`, `indptr` in-place (zero extra VRAM!).
        """
        ensure_csb_upstream_ready()
        from hcu_sglang.layers.attention.csb._semblo.flat_index import (
            assign_flat_buckets,
            fit_flat_codebook,
            routing_space,
        )
        from hcu_sglang.layers.attention.csb._semblo.page_align import _PACK_ALIGN, _page_align_order

        cfg = self.config
        L = k_post.shape[0]
        hkv = self.num_kv_heads
        d = self.head_dim
        device = k_post.device
        dtype = k_post.dtype
        route_dtype = k_route.dtype
        C = cfg.num_clusters
        page_align = cfg.page_size
        sink = cfg.sink_tokens

        positions = torch.arange(L, device=device, dtype=torch.int32)
        codebooks_list = []
        posting_rows = []
        indptr_rows = []
        size_rows = []
        orig_bucket_rows = []

        gen = torch.Generator(device=device).manual_seed(0)
        for h in range(hkv):
            sp = routing_space(k_route[:, h])
            if sink > 0 and sink < L:
                cents_rest = fit_flat_codebook(
                    sp[sink:],
                    C - 1,
                    num_iters=cfg.kmeans_iters,
                    sample_size=cfg.kmeans_sample_size,
                    generator=gen,
                )
                assign_rest = assign_flat_buckets(sp[sink:], cents_rest) + 1
                assign = torch.empty(L, device=device, dtype=assign_rest.dtype)
                assign[:sink] = 0
                assign[sink:] = assign_rest
                unit_rest = routing_space(cents_rest)
                unit = torch.zeros((C, d), device=device, dtype=unit_rest.dtype)
                unit[1:] = unit_rest
            else:
                cents = fit_flat_codebook(
                    sp,
                    C,
                    num_iters=cfg.kmeans_iters,
                    sample_size=cfg.kmeans_sample_size,
                    generator=gen,
                )
                assign = assign_flat_buckets(sp, cents)
                unit = routing_space(cents)

            order = torch.argsort(assign, stable=True)
            counts = torch.bincount(assign, minlength=C).to(torch.int32)
            order_p, indptr_p, _ = _page_align_order(order, counts, positions, page_align)

            desc = torch.stack(list(unit.chunk(2, dim=-1)), dim=0).to(route_dtype)
            codebooks_list.append(desc)
            posting_rows.append(positions[order_p].to(torch.int32).contiguous())
            indptr_rows.append(indptr_p.contiguous())
            size_rows.append(counts.contiguous())
            orig_bucket_rows.append(assign.to(torch.int32).contiguous())

        width = max(int(r.numel()) for r in posting_rows)
        posting_rows = [
            r if r.numel() == width else torch.cat([r, r[:1].expand(width - r.numel())])
            for r in posting_rows
        ]
        posting = torch.stack(posting_rows, dim=0).contiguous()
        indptr = torch.stack(indptr_rows, dim=0).contiguous()
        sizes = torch.stack(size_rows, dim=0).contiguous()
        codebooks = torch.stack(codebooks_list, dim=0).contiguous()
        orig_bucket = torch.stack(orig_bucket_rows, dim=0).contiguous()

        pad = (-width) % _PACK_ALIGN
        packed_len = width + pad

        idx_exp = posting.to(torch.int64).t().unsqueeze(-1).expand(-1, -1, d)

        if self.arena is not None:
            arena = self.arena
            if packed_len > arena.max_packed_len:
                del idx_exp
                raise RuntimeError(
                    f"CSB packed_len={packed_len} (L={L}) exceeds "
                    f"CSB_GRAPH_MAX_TOKENS={arena.max_packed_len}. "
                    f"Set CSB_GRAPH_MAX_TOKENS>={packed_len} or CSB_CUDA_GRAPH=0."
                )
            if arena.kv_dtype == dtype:
                # BF16 static arena: gather directly into arena (zero transient buffer)
                torch.gather(k_post, 0, idx_exp, out=arena.packed_kv[0, :width])
                torch.gather(v_post, 0, idx_exp, out=arena.packed_kv[1, :width])
                del idx_exp
                if pad > 0:
                    arena.packed_kv[:, width:packed_len].zero_()
                prefill_packed_kv = arena.packed_kv[:, :packed_len]
            else:
                # FP8 static arena: gather into transient 1-layer BF16 buffer for BW1000
                # flash_attn kv_outer Prefill, then cast in-place into FP8 arena!
                prefill_packed_kv = torch.zeros(
                    (2, packed_len, hkv, d), device=device, dtype=dtype
                )
                torch.gather(k_post, 0, idx_exp, out=prefill_packed_kv[0, :width])
                torch.gather(v_post, 0, idx_exp, out=prefill_packed_kv[1, :width])
                del idx_exp
                arena.packed_kv[:, :packed_len].copy_(prefill_packed_kv)

            arena.posting[:, :width].copy_(posting)
            if pad > 0:
                arena.posting[:, width:packed_len].zero_()
            arena.codebooks.copy_(codebooks)
            arena.sizes.copy_(sizes)
            arena.indptr.copy_(indptr)

            return (
                {
                    "codebooks": arena.codebooks,
                    "posting": arena.posting[:, :packed_len],
                    "indptr": arena.indptr,
                    "sizes": arena.sizes,
                    "packed_kv": prefill_packed_kv,
                },
                orig_bucket,
            )

        packed_kv = torch.empty((2, packed_len, hkv, d), device=device, dtype=dtype)
        if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            torch.gather(
                k_post.view(torch.uint8),
                0,
                idx_exp,
                out=packed_kv[0, :width].view(torch.uint8),
            )
            torch.gather(
                v_post.view(torch.uint8),
                0,
                idx_exp,
                out=packed_kv[1, :width].view(torch.uint8),
            )
            if pad > 0:
                packed_kv[:, width:packed_len].view(torch.uint8).zero_()
        else:
            torch.gather(k_post, 0, idx_exp, out=packed_kv[0, :width])
            torch.gather(v_post, 0, idx_exp, out=packed_kv[1, :width])
            if pad > 0:
                packed_kv[:, width:packed_len].zero_()
        del idx_exp

        posting_pad = torch.zeros((hkv, packed_len), device=device, dtype=torch.int32)
        posting_pad[:, :width] = posting

        return (
            {
                "codebooks": codebooks,
                "posting": posting_pad,
                "indptr": indptr,
                "sizes": sizes,
                "packed_kv": packed_kv,
            },
            orig_bucket,
        )

    def _run_csb_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        forward_batch,
        prompt_len: int,
        rid: Optional[str],
        hybrid_kv_write: bool = False,
        out_cache_loc_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ensure_csb_upstream_ready()
        from flash_attn import flash_attn_varlen_func
        from hcu_sglang.layers.attention.csb._semblo.fused_select import theta_select_bitmask_flat
        from hcu_sglang.layers.attention.csb._semblo.kv_outer import kv_outer_attention
        from hcu_sglang.layers.attention.csb._semblo.trivial_router import trivial_router_vectors

        cfg = self.config
        t0 = time.perf_counter() if cfg.debug else 0.0

        device = q.device
        dtype = q.dtype
        hq = self.num_heads
        hkv = self.num_kv_heads
        d = self.head_dim
        L = prompt_len
        C = cfg.num_clusters
        K = cfg.target_tokens_for(L)
        g_union = cfg.g_union
        q_chunk = cfg.q_chunk
        cap = cfg.dense_prefix_x * K
        sink = cfg.sink_tokens

        q_post = q.view(L, hq, d)
        k_post = k.view(L, hkv, d).contiguous()
        v_post = v.reshape(L, hkv, d).contiguous()

        kv_pool = _resolve_kv_pool(forward_batch) if hybrid_kv_write else None
        use_fp8_prefill = (self.arena is None) and _should_use_fp8_prefill(kv_pool, cfg)

        pre_rope = self._pre_rope
        self._pre_rope = None

        if cfg.routing_keys == "pre" and pre_rope is not None:
            k_route, q_pre_saved, sparse_start = pre_rope
        else:
            k_route = k_post
            q_pre_saved = None
            sparse_start = L

        if use_fp8_prefill:
            k_kv = k_post.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            v_kv = v_post.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        else:
            k_kv = k_post
            v_kv = v_post

        # 1. Build flat k-means index on k_route & pack post-RoPE (k_kv, v_kv)
        idx, orig_bucket = self._build_index_and_pack(k_route, k_kv, v_kv)
        if k_route is not k_post:
            del k_route
        else:
            k_route = None
        if use_fp8_prefill:
            # k_kv / v_kv hold the FP8 copies; k_post / v_post are no longer needed (~0.95 GiB at 250K TP=1)
            k_post = None
            v_post = None

        codebooks = idx["codebooks"]
        indptr = idx["indptr"]
        packed_kv = idx["packed_kv"]

        # 2. Chunked CSB kv_outer prefill (reuse q_post in-place chunk-by-chunk to save ~2.86 GiB at 250K TP=1!)
        out = q_post if q_post.is_contiguous() else torch.empty((L, hq, d), device=device, dtype=dtype)
        table_cache: dict = {}

        for c_start in range(0, L, q_chunk):
            c_end = min(c_start + q_chunk, L)
            qn = c_end - c_start
            q_post_chunk = q_post[c_start:c_end]

            if c_start <= cap:
                cu_q = torch.tensor([0, qn], device=device, dtype=torch.int32)
                cu_k = torch.tensor([0, c_end], device=device, dtype=torch.int32)
                q_dc = (
                    q_post_chunk.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    if use_fp8_prefill
                    else q_post_chunk
                )
                o_dc = flash_attn_varlen_func(
                    q_dc,
                    k_kv[:c_end],
                    v_kv[:c_end],
                    cu_q,
                    cu_k,
                    qn,
                    c_end,
                    softmax_scale=self.scaling,
                    causal=True,
                )
                out[c_start:c_end].copy_(o_dc)
                del o_dc
                continue

            if cfg.routing_keys == "pre" and q_pre_saved is not None:
                rel0 = c_start - sparse_start
                rel1 = c_end - sparse_start
                if 0 < self.rotary_dim < d:
                    q_route_chunk = torch.cat(
                        (
                            q_pre_saved[rel0:rel1],
                            q_post_chunk[:, :, self.rotary_dim :],
                        ),
                        dim=-1,
                    ).contiguous()
                else:
                    q_route_chunk = q_pre_saved[rel0:rel1]
            else:
                q_route_chunk = q_post_chunk

            nb = (qn + g_union - 1) // g_union
            prefix_sizes = _compute_prefix_sizes(orig_bucket, c_start, C)
            causal_sizes_nb = prefix_sizes[None].expand(nb, -1, -1).contiguous()

            vectors = trivial_router_vectors(q_route_chunk, 1).unsqueeze(2).contiguous()
            if q_route_chunk is not q_post_chunk and q_route_chunk is not q_pre_saved:
                del q_route_chunk

            logmix = torch.zeros((qn, hq, 1), device=device, dtype=torch.float32)
            bitmask = torch.zeros((nb, hkv, C // 32), dtype=torch.int32, device=device)
            qmask = torch.zeros((qn, hkv, C // 32), dtype=torch.int32, device=device)

            sel_budget = max(0, K - sink) if sink > 0 else K
            theta_select_bitmask_flat(
                vectors,
                logmix,
                codebooks,
                causal_sizes_nb,
                bitmask,
                temperature=cfg.temperature,
                beta=cfg.beta,
                target_tokens=sel_budget,
                g_union=g_union,
                qmask=qmask,
            )
            if sink > 0:
                qmask[:, :, 0] |= 1

            local_kv = torch.stack(
                (k_kv[c_start:c_end], v_kv[c_start:c_end]), dim=0
            ).contiguous()

            o_chunk, _ = kv_outer_attention(
                q_post_chunk,
                packed_kv,
                qmask,
                prefix_sizes,
                indptr,
                sm_scale=self.scaling,
                page_size=cfg.page_size,
                aligned=True,
                local_kv=local_kv,
                table_cache=table_cache,
            )
            out[c_start:c_end] = o_chunk

        packed_len_dbg = packed_kv.shape[1]
        if hybrid_kv_write and kv_pool is not None:
            write_loc = (
                out_cache_loc_override
                if out_cache_loc_override is not None
                else forward_batch.out_cache_loc
            )
            _write_kv_buffer(kv_pool, self._attn_layer, write_loc, k_kv, v_kv)
        del q_pre_saved, orig_bucket, k_post, v_post, k_kv, v_kv, table_cache

        # 3. Finalize decode state:
        #    - prefill_hybrid: KV already written to SGLang native pool; free ALL CSB buffers!
        #    - full_graph: update static arena metadata in-place and drop transient BF16 buffer
        #    - eager: allocate dynamic CSBRequestState for eager CSB decode
        if hybrid_kv_write:
            del packed_kv, idx
        elif self.arena is not None:
            # Drop transient BF16 prefill buffer immediately if arena stores FP8
            del packed_kv, idx
            arena = self.arena
            arena.update_suffix_table_for_prompt(L)
            arena.plen32.fill_(L)
            arena.target_tokens32.fill_(K)
            arena.sink32.fill_(sink)
        else:
            stored_packed_kv = (
                idx["packed_kv"].to(torch.float8_e5m2).contiguous()
                if cfg.kv_dtype == "fp8_e5m2"
                else idx["packed_kv"]
            )
            bs_suf = cfg.page_size
            prompt_blk_start = L // bs_suf
            first_blk_rem = L % bs_suf
            max_suf = cfg.max_suffix_tokens
            n_suf_blks = (max_suf + first_blk_rem + bs_suf - 1) // bs_suf

            suffix_kv = torch.zeros(
                (2, n_suf_blks, bs_suf, hkv, d), device=device, dtype=dtype
            )
            suffix_table = torch.zeros(
                (1, prompt_blk_start + n_suf_blks), device=device, dtype=torch.int32
            )
            suffix_table[
                0, prompt_blk_start : prompt_blk_start + n_suf_blks
            ] = torch.arange(n_suf_blks, device=device, dtype=torch.int32)
            plen32 = torch.tensor([L], device=device, dtype=torch.int32)

            req_pool_idx = -1
            req_pool = getattr(forward_batch, "req_pool_indices", None)
            if req_pool is not None and req_pool.numel() >= 1:
                req_pool_idx = int(req_pool[0].item())

            self.state = CSBRequestState(
                rid=rid,
                req_pool_idx=req_pool_idx,
                prompt_len=L,
                target_tokens=K,
                codebooks=idx["codebooks"],
                posting=idx["posting"],
                indptr=idx["indptr"],
                sizes=idx["sizes"],
                packed_kv=stored_packed_kv,
                suffix_kv=suffix_kv,
                suffix_table=suffix_table,
                plen32=plen32,
                bs_suf=bs_suf,
                prompt_blk_start=prompt_blk_start,
                n_suffix_blks=n_suf_blks,
                max_suffix_tokens=max_suf,
                decode_steps=0,
            )

        if cfg.debug:
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "[hcu_sglang.csb] layer=%d PREFILL L=%d K=%d packed=%d graph=%s rid=%s (%.1f ms)",
                self.layer_id,
                L,
                K,
                packed_len_dbg,
                self.arena is not None,
                rid,
                dt_ms,
            )

        return out.view(L, hq * d)

    def _run_csb_decode_graph(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """100% HIP-Graph-safe decode step: zero host syncs, zero dynamic allocations."""
        arena = self.arena
        cfg = self.config
        hq = self.num_heads
        hkv = self.num_kv_heads
        d = self.head_dim

        q_post = q.view(hq, d)
        k_post = k.view(hkv, d)
        # For bs=1, v from qkv.split has stride (9216, 1) -> view(hkv, d) is contiguous (D, 1)!
        v_post = (
            v.view(hkv, d)
            if v.stride(-1) == 1
            else arena.v_tmp_buf.copy_(v.reshape(hkv, d))
        )

        q_route = arena.q_pre_buf if cfg.routing_keys == "pre" else q_post.unsqueeze(0)

        # Pass SGLang's GPU position tensor directly (kernels cast int32/int64 -> int64),
        # eliminating 10 pos32.copy_ kernel launches per decode token!
        pos_1d = positions[0, 0:1] if positions.ndim == 2 else positions[0:1]

        hcu_fused_decode_run_graph(
            q_post,
            q_route,
            k_post,
            v_post,
            arena.packed_kv,
            arena.posting,
            arena.codebooks,
            arena.sizes,
            arena.indptr,
            arena.suffix_kv,
            arena.suffix_table,
            pos_1d,
            arena.plen32,
            arena.target_tokens32,
            arena.sink32,
            self._graph_ws,
            arena.out_dec,
            temperature=cfg.temperature,
            beta=cfg.beta,
            sm_scale=self.scaling,
            block_n=cfg.decode_block_n,
            num_stages=1,
            num_warps=4,
            bs_suf=arena.bs_suf,
            tile=cfg.decode_tile,
            max_tiles=arena.max_tiles,
        )
        return arena.out_dec.view(1, hq * d)

    def _run_csb_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
    ) -> torch.Tensor:
        st = self.state
        assert st is not None
        cfg = self.config

        if st.decode_steps >= st.max_suffix_tokens:
            st.grow_suffix(st.decode_steps + 1)

        hq = self.num_heads
        hkv = self.num_kv_heads
        d = self.head_dim

        q_post = q.view(hq, d).contiguous()
        k_post = k.view(hkv, d).contiguous()
        v_post = v.reshape(hkv, d).contiguous()

        q_pre = self._pre_rope
        self._pre_rope = None
        if cfg.routing_keys == "pre" and q_pre is not None:
            q_route = q_pre
        else:
            q_route = q_post.unsqueeze(0)

        pos_1d = positions[0] if positions.ndim == 2 else positions
        pos32 = pos_1d.reshape(1).to(torch.int32)

        ws = self.shared.get_decode_workspace(
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=d,
            num_clusters=cfg.num_clusters,
            device=q.device,
        )
        out_dec = torch.empty((hq, d), device=q.device, dtype=q.dtype)
        max_tiles = (st.max_suffix_tokens + cfg.decode_tile - 1) // cfg.decode_tile

        hcu_fused_decode_run(
            q_post,
            q_route,
            k_post,
            v_post,
            st.packed_kv,
            st.posting,
            st.codebooks,
            st.sizes,
            st.indptr,
            st.suffix_kv,
            st.suffix_table,
            pos32,
            st.plen32,
            ws,
            out_dec,
            temperature=cfg.temperature,
            beta=cfg.beta,
            target_tokens=st.target_tokens,
            sm_scale=self.scaling,
            block_n=cfg.decode_block_n,
            num_stages=1,
            num_warps=4,
            bs_suf=st.bs_suf,
            tile=cfg.decode_tile,
            max_tiles=max_tiles,
        )
        st.decode_steps += 1

        if cfg.debug and (st.decode_steps == 1 or st.decode_steps % 64 == 0):
            logger.info(
                "[hcu_sglang.csb] layer=%d DECODE step=%d L=%d K=%d rtok=%s",
                self.layer_id,
                st.decode_steps,
                st.prompt_len,
                st.target_tokens,
                ws.rtokens.tolist(),
            )

        return out_dec.view(1, hq * d)
