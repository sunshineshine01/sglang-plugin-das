# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU FlashAttention varlen & LDS-safe decode shims for CSB sparse attention.

Strictly self-contained inside `hcu_sglang.layers.attention.csb` — performs ZERO
monkey-patching on SGLang, `hcu_adapter`, LightOp, MoE, Linear, or GDN modules.

Key HCU platform constraints handled here:
1. Wraps Hygon `flash_attn` varlen / paged-KV APIs to match the `kv_outer`
   calling convention (`block_table` with `page_size % 64 == 0`, partial last
   pages via `seqused_k` / `cu_seqlens_k`, and `return_softmax_lse=True`).
2. Explicitly masks `qlen > 0, klen == 0` rows (`out = 0`, `lse = -inf`) via a
   lightweight GPU Triton kernel without host synchronization.
3. Provides 64 KB LDS-safe (`num_stages=1`) Triton decode kernels for optional
   `CSB_MODE=full_graph` execution across both `gfx936` (BW1000) and `gfx938`
   (BW1101).
"""

from __future__ import annotations

import inspect
import os

import torch
import triton
import triton.language as tl
from flash_attn import flash_attn_varlen_func as _hygon_fa_varlen


@triton.jit
def _bw1000_decode_select_kernel_graph(
    rstart_ptr, rlen_ptr, rcum_ptr,   # [Hkv, C] int32 out
    rcount_ptr, rtokens_ptr,          # [Hkv] int32 out
    prob_ws_ptr,                      # [Hkv, C] fp32 scratch, one row per program
    q_ptr,                            # [Hkv, T, 2, DF] bf16 routing vectors
    cb_ptr,                           # [Hkv, 2, C, DF] bf16
    sizes_ptr,                        # [Hkv, C] int32
    indptr_ptr,                       # [Hkv, C + 1] int32
    target_tokens_ptr,                # [1] int32 GPU scalar (dynamic across replays)
    sink_tokens_ptr,                  # [1] int32 GPU scalar (dynamic across replays)
    inv_temperature, beta,
    stride_q0, stride_q1, stride_q2, stride_q3,
    stride_c0, stride_c1, stride_c2, stride_c3,
    stride_z0, stride_z1,
    stride_i0, stride_i1,
    stride_r0, stride_r1,
    T: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    DF: tl.constexpr,
    TILE_C: tl.constexpr,
    ITERS: tl.constexpr,
):
    """HIP-Graph-safe decode cluster selector reading target_tokens & sink_tokens from GPU."""
    kv_head = tl.program_id(0)
    offs_r = tl.arange(0, ROWS)
    offs_d = tl.arange(0, DF)
    offs_c = tl.arange(0, TILE_C)
    row_live = offs_r < T
    t_idx = tl.where(row_live, offs_r, 0)
    qbase = kv_head * stride_q0 + t_idx * stride_q1
    q0 = tl.load(
        q_ptr + qbase[:, None] + 0 * stride_q2 + offs_d[None, :] * stride_q3,
        mask=row_live[:, None],
        other=0.0,
    )
    q1 = tl.load(
        q_ptr + qbase[:, None] + 1 * stride_q2 + offs_d[None, :] * stride_q3,
        mask=row_live[:, None],
        other=0.0,
    )
    # Pass 1: per-component log-sum-exp over all clusters
    m_r = tl.full([ROWS], -float("inf"), tl.float32)
    l_r = tl.zeros([ROWS], tl.float32)
    for c0 in tl.range(0, C, TILE_C):
        cols = c0 + offs_c
        cb0 = tl.load(
            cb_ptr + kv_head * stride_c0 + 0 * stride_c1
            + cols[:, None] * stride_c2 + offs_d[None, :] * stride_c3
        )
        cb1 = tl.load(
            cb_ptr + kv_head * stride_c0 + 1 * stride_c1
            + cols[:, None] * stride_c2 + offs_d[None, :] * stride_c3
        )
        sc = (tl.dot(q0, tl.trans(cb0)) + tl.dot(q1, tl.trans(cb1))) * inv_temperature
        m_new = tl.maximum(m_r, tl.max(sc, axis=1))
        l_r = l_r * tl.exp(m_r - m_new) + tl.sum(tl.exp(sc - m_new[:, None]), axis=1)
        m_r = m_new
    lse = m_r + tl.log(l_r)
    # Pass 2: cluster probabilities summed over GQA components
    for c0 in tl.range(0, C, TILE_C):
        cols = c0 + offs_c
        cb0 = tl.load(
            cb_ptr + kv_head * stride_c0 + 0 * stride_c1
            + cols[:, None] * stride_c2 + offs_d[None, :] * stride_c3
        )
        cb1 = tl.load(
            cb_ptr + kv_head * stride_c0 + 1 * stride_c1
            + cols[:, None] * stride_c2 + offs_d[None, :] * stride_c3
        )
        sc = (tl.dot(q0, tl.trans(cb0)) + tl.dot(q1, tl.trans(cb1))) * inv_temperature
        w = tl.exp(sc - lse[:, None])
        w = tl.where(row_live[:, None], w, 0.0)
        tl.store(prob_ws_ptr + kv_head * stride_r0 + cols * stride_r1, tl.sum(w, axis=0))
    tl.debug_barrier()
    # Threshold bisection on [C]
    offs_all = tl.arange(0, C)
    prob = tl.load(prob_ws_ptr + kv_head * stride_r0 + offs_all * stride_r1)
    real_sizes = tl.load(sizes_ptr + kv_head * stride_z0 + offs_all * stride_z1).to(tl.float32)
    target_tokens = tl.load(target_tokens_ptr)
    sink_tokens = tl.load(sink_tokens_ptr)
    fzero = tl.zeros([1], tl.float32)
    is_sink = (offs_all == 0) & (sink_tokens > 0)
    sizes = tl.where(is_sink, fzero, real_sizes)
    budget = tl.maximum(target_tokens - sink_tokens, 0).to(tl.float32)
    live = sizes > 0.0
    neg_inf = tl.full([1], -3.4e38, tl.float32)
    big = tl.full([1], 3.4e38, tl.float32)
    tiny = tl.full([1], 1e-38, tl.float32)
    fone = tl.full([1], 1.0, tl.float32)
    score = tl.log(tl.maximum(prob, tiny))
    if beta != 0.0:
        score = score - beta * tl.log(fone + sizes)
    score = tl.where(live, score, neg_inf)
    hi = tl.max(score) + 1e-6
    lo = tl.min(tl.where(live, score, big)) - 1e-6
    lo = tl.minimum(lo, hi - 1e-5)
    # Use <= so 1-cluster exact-dense (L <= L) and K=L select all live clusters deterministically
    all_fit = tl.sum(tl.where(live, sizes, fzero)) <= budget
    for _it in tl.static_range(ITERS):
        mid = (lo + hi) * 0.5
        above = tl.sum(tl.where(score >= mid, sizes, fzero))
        reach = above >= budget
        lo = tl.where(reach, mid, lo)
        hi = tl.where(reach, hi, mid)
    theta = tl.where(all_fit, -3.4e38, lo)
    sel = (live & (score >= theta)) | (is_sink & (real_sizes > 0.0))
    # CSR emission in cluster order
    sel_i = sel.to(tl.int32)
    sel_len = tl.where(sel, real_sizes, fzero).to(tl.int32)
    pos = tl.cumsum(sel_i, axis=0) - sel_i
    cum = tl.cumsum(sel_len, axis=0) - sel_len
    bstart = tl.load(indptr_ptr + kv_head * stride_i0 + offs_all * stride_i1, mask=sel, other=0)
    out_base = kv_head * stride_r0
    tl.store(rstart_ptr + out_base + pos * stride_r1, bstart, mask=sel)
    tl.store(rlen_ptr + out_base + pos * stride_r1, sel_len, mask=sel)
    tl.store(rcum_ptr + out_base + pos * stride_r1, cum, mask=sel)
    tl.store(rcount_ptr + kv_head, tl.sum(sel_i))
    tl.store(rtokens_ptr + kv_head, tl.sum(sel_len))


@triton.jit
def _bw1000_decode_select_fused_norm_kernel(
    rstart_ptr, rlen_ptr, rcum_ptr,   # [Hkv, C] int32 out
    rcount_ptr, rtokens_ptr,          # [Hkv] int32 out
    prob_ws_ptr,                      # [Hkv, C] fp32 scratch, one row per program
    q_raw_ptr,                        # [Hq, D] bf16 raw unnormalized q_pre
    cb_ptr,                           # [Hkv, 2, C, DF] bf16
    sizes_ptr,                        # [Hkv, C] int32
    indptr_ptr,                       # [Hkv, C + 1] int32
    target_tokens_ptr,                # [1] int32 GPU scalar
    sink_tokens_ptr,                  # [1] int32 GPU scalar
    inv_temperature, beta,
    stride_q0, stride_q1,
    stride_c0, stride_c1, stride_c2, stride_c3,
    stride_z0, stride_z1,
    stride_i0, stride_i1,
    stride_r0, stride_r1,
    T: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    DF: tl.constexpr,
    TILE_C: tl.constexpr,
    ITERS: tl.constexpr,
):
    """Fused L2-norm + cluster selector (eliminates separate trivial_router kernel)."""
    kv_head = tl.program_id(0)
    offs_r = tl.arange(0, ROWS)
    offs_d = tl.arange(0, DF)
    offs_c = tl.arange(0, TILE_C)
    row_live = offs_r < T
    head = kv_head * T + tl.where(row_live, offs_r, 0)
    q0_raw = tl.load(
        q_raw_ptr + head[:, None] * stride_q0 + offs_d[None, :] * stride_q1,
        mask=row_live[:, None],
        other=0.0,
    ).to(tl.float32)
    q1_raw = tl.load(
        q_raw_ptr + head[:, None] * stride_q0 + (DF + offs_d)[None, :] * stride_q1,
        mask=row_live[:, None],
        other=0.0,
    ).to(tl.float32)
    # Match trivial_router_vectors(q_pre, 1) exact rounding chain in registers
    norm = tl.sqrt(tl.sum(q0_raw * q0_raw, axis=1) + tl.sum(q1_raw * q1_raw, axis=1))
    inv_n = 1.0 / tl.maximum(norm, 1e-12)
    q0_u = (q0_raw * inv_n[:, None]).to(tl.bfloat16).to(tl.float32)
    q1_u = (q1_raw * inv_n[:, None]).to(tl.bfloat16).to(tl.float32)
    norm2 = tl.sqrt(tl.sum(q0_u * q0_u, axis=1) + tl.sum(q1_u * q1_u, axis=1))
    inv_n2 = 1.0 / tl.maximum(norm2, 1e-12)
    q0 = (q0_u * inv_n2[:, None]).to(tl.bfloat16)
    q1 = (q1_u * inv_n2[:, None]).to(tl.bfloat16)

    m_r = tl.full([ROWS], -float("inf"), tl.float32)
    l_r = tl.zeros([ROWS], tl.float32)
    for c0 in tl.range(0, C, TILE_C):
        cols = c0 + offs_c
        cb0 = tl.load(
            cb_ptr + kv_head * stride_c0 + 0 * stride_c1
            + cols[:, None] * stride_c2 + offs_d[None, :] * stride_c3
        )
        cb1 = tl.load(
            cb_ptr + kv_head * stride_c0 + 1 * stride_c1
            + cols[:, None] * stride_c2 + offs_d[None, :] * stride_c3
        )
        sc = (tl.dot(q0, tl.trans(cb0)) + tl.dot(q1, tl.trans(cb1))) * inv_temperature
        m_new = tl.maximum(m_r, tl.max(sc, axis=1))
        l_r = l_r * tl.exp(m_r - m_new) + tl.sum(tl.exp(sc - m_new[:, None]), axis=1)
        m_r = m_new
    lse = m_r + tl.log(l_r)
    for c0 in tl.range(0, C, TILE_C):
        cols = c0 + offs_c
        cb0 = tl.load(
            cb_ptr + kv_head * stride_c0 + 0 * stride_c1
            + cols[:, None] * stride_c2 + offs_d[None, :] * stride_c3
        )
        cb1 = tl.load(
            cb_ptr + kv_head * stride_c0 + 1 * stride_c1
            + cols[:, None] * stride_c2 + offs_d[None, :] * stride_c3
        )
        sc = (tl.dot(q0, tl.trans(cb0)) + tl.dot(q1, tl.trans(cb1))) * inv_temperature
        w = tl.exp(sc - lse[:, None])
        w = tl.where(row_live[:, None], w, 0.0)
        tl.store(prob_ws_ptr + kv_head * stride_r0 + cols * stride_r1, tl.sum(w, axis=0))
    tl.debug_barrier()
    offs_all = tl.arange(0, C)
    prob = tl.load(prob_ws_ptr + kv_head * stride_r0 + offs_all * stride_r1)
    real_sizes = tl.load(sizes_ptr + kv_head * stride_z0 + offs_all * stride_z1).to(tl.float32)
    target_tokens = tl.load(target_tokens_ptr)
    sink_tokens = tl.load(sink_tokens_ptr)
    fzero = tl.zeros([1], tl.float32)
    is_sink = (offs_all == 0) & (sink_tokens > 0)
    sizes = tl.where(is_sink, fzero, real_sizes)
    budget = tl.maximum(target_tokens - sink_tokens, 0).to(tl.float32)
    live = sizes > 0.0
    neg_inf = tl.full([1], -3.4e38, tl.float32)
    big = tl.full([1], 3.4e38, tl.float32)
    tiny = tl.full([1], 1e-38, tl.float32)
    fone = tl.full([1], 1.0, tl.float32)
    score = tl.log(tl.maximum(prob, tiny))
    if beta != 0.0:
        score = score - beta * tl.log(fone + sizes)
    score = tl.where(live, score, neg_inf)
    hi = tl.max(score) + 1e-6
    lo = tl.min(tl.where(live, score, big)) - 1e-6
    lo = tl.minimum(lo, hi - 1e-5)
    all_fit = tl.sum(tl.where(live, sizes, fzero)) <= budget
    for _it in tl.static_range(ITERS):
        mid = (lo + hi) * 0.5
        above = tl.sum(tl.where(score >= mid, sizes, fzero))
        reach = above >= budget
        lo = tl.where(reach, mid, lo)
        hi = tl.where(reach, hi, mid)
    theta = tl.where(all_fit, -3.4e38, lo)
    sel = (live & (score >= theta)) | (is_sink & (real_sizes > 0.0))
    sel_i = sel.to(tl.int32)
    sel_len = tl.where(sel, real_sizes, fzero).to(tl.int32)
    pos = tl.cumsum(sel_i, axis=0) - sel_i
    cum = tl.cumsum(sel_len, axis=0) - sel_len
    bstart = tl.load(indptr_ptr + kv_head * stride_i0 + offs_all * stride_i1, mask=sel, other=0)
    out_base = kv_head * stride_r0
    tl.store(rstart_ptr + out_base + pos * stride_r1, bstart, mask=sel)
    tl.store(rlen_ptr + out_base + pos * stride_r1, sel_len, mask=sel)
    tl.store(rcum_ptr + out_base + pos * stride_r1, cum, mask=sel)
    tl.store(rcount_ptr + kv_head, tl.sum(sel_i))
    tl.store(rtokens_ptr + kv_head, tl.sum(sel_len))


@triton.jit
def _bw1000_decode_attend_fp8_kernel(
    pacc_ptr, pm_ptr, pl_ptr,
    q_ptr,
    kv_ptr,          # [2, W, Hkv, D] float8_e5m2
    pos_ptr,
    rstart_ptr, rlen_ptr, rcum_ptr, rcount_ptr, rtokens_ptr,
    suffix_kv_ptr,   # [2, NBLK, BS, Hkv, D] bf16
    table_ptr,
    qpos_ptr,        # [1] int32 or int64
    plen_ptr,        # [1] int32
    sm_scale, umax,
    stride_q0, stride_q1,
    stride_kv0, stride_kv1, stride_kv2, stride_kv3,
    stride_p0, stride_p1,
    stride_r0, stride_r1,
    stride_s0, stride_s1, stride_s2, stride_s3, stride_s4,
    stride_pa0, stride_pa1, stride_pa2,
    stride_pm0, stride_pm1,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SUFFIX_SPLITS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    TILE: tl.constexpr,
    MAX_TILES: tl.constexpr,
    BS: tl.constexpr,
):
    """BW1000 FP8 (float8_e5m2) CSB decode attend kernel (2x lower KV bandwidth + FP32 PV dot)."""
    kv_head = tl.program_id(0)
    split = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    head = kv_head * G + offs_m
    m_valid = offs_m < G
    q = tl.load(q_ptr + head[:, None] * stride_q0 + offs_d[None, :] * stride_q1,
                mask=m_valid[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    q_pos = tl.load(qpos_ptr).to(tl.int64)
    r_base = kv_head * stride_r0
    if split < NUM_SPLITS:
        offs_n = tl.arange(0, BLOCK_N)
        count = tl.minimum(tl.load(rtokens_ptr + kv_head), umax)
        rcount = tl.load(rcount_ptr + kv_head)
        per_split = tl.cdiv(tl.cdiv(count, BLOCK_N), NUM_SPLITS) * BLOCK_N
        lo_n = split * per_split
        hi_n = tl.minimum(lo_n + per_split, count)
        for n_start in range(lo_n, hi_n, BLOCK_N):
            o = n_start + offs_n
            n_ok = o < hi_n
            lo_r = tl.zeros([BLOCK_N], tl.int32)
            hi_r = tl.zeros([BLOCK_N], tl.int32) + rcount
            for _ in tl.static_range(SEARCH_STEPS):
                mid = (lo_r + hi_r) // 2
                probe = n_ok & (mid < rcount)
                cm = tl.load(rcum_ptr + r_base + mid * stride_r1, mask=probe, other=0)
                right = probe & (cm <= o)
                lo_r = tl.where(right, mid + 1, lo_r)
                hi_r = tl.where(right, hi_r, mid)
            r = tl.maximum(lo_r - 1, 0)
            start = tl.load(rstart_ptr + r_base + r * stride_r1, mask=n_ok, other=0)
            cum = tl.load(rcum_ptr + r_base + r * stride_r1, mask=n_ok, other=0)
            idx = (start + (o - cum)).to(tl.int64)
            k = tl.load(kv_ptr + idx[None, :] * stride_kv1 + kv_head * stride_kv2
                        + offs_d[:, None] * stride_kv3,
                        mask=n_ok[None, :], other=0.0).to(tl.bfloat16)
            key_pos = tl.load(pos_ptr + kv_head * stride_p0 + idx * stride_p1,
                              mask=n_ok, other=2147483647).to(tl.int64)
            scores = tl.dot(q, k).to(tl.float32) * sm_scale
            keep = n_ok[None, :] & (key_pos[None, :] <= q_pos) & m_valid[:, None]
            scores = tl.where(keep, scores, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
            p = tl.exp(scores - m_safe[:, None])
            p = tl.where(keep, p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(kv_ptr + stride_kv0 + idx[:, None] * stride_kv1 + kv_head * stride_kv2
                        + offs_d[None, :] * stride_kv3,
                        mask=n_ok[:, None], other=0.0).to(tl.float32)
            acc += tl.dot(p, v)
            m_i = m_new
    else:
        offs_t = tl.arange(0, TILE)
        plen = tl.load(plen_ptr).to(tl.int64)
        live_tiles = tl.minimum(tl.maximum((q_pos - plen) // TILE + 1, 1), MAX_TILES)
        s = split - NUM_SPLITS
        per = tl.cdiv(live_tiles, SUFFIX_SPLITS)
        t_lo = s * per
        t_hi = tl.minimum(t_lo + per, live_tiles)
        for t in range(t_lo, t_hi):
            pos = plen + t * TILE + offs_t
            ok = pos <= q_pos
            block = pos // BS
            physical = tl.load(table_ptr + block, mask=ok, other=0).to(tl.int64)
            off = pos - block * BS
            src = physical * stride_s1 + off * stride_s2 + kv_head * stride_s3
            k = tl.load(suffix_kv_ptr + src[None, :] + offs_d[:, None] * stride_s4,
                        mask=ok[None, :], other=0.0)
            scores = tl.dot(q, k).to(tl.float32) * sm_scale
            keep = ok[None, :] & m_valid[:, None]
            scores = tl.where(keep, scores, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
            p = tl.exp(scores - m_safe[:, None])
            p = tl.where(keep, p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(suffix_kv_ptr + stride_s0 + src[:, None] + offs_d[None, :] * stride_s4,
                        mask=ok[:, None], other=0.0)
            acc += tl.dot(p, v.to(tl.float32))
            m_i = m_new
    tl.store(pacc_ptr + head[:, None] * stride_pa0 + split * stride_pa1 + offs_d[None, :] * stride_pa2,
             acc, mask=m_valid[:, None])
    pm = head * stride_pm0 + split * stride_pm1
    tl.store(pm_ptr + pm, m_i, mask=m_valid)
    tl.store(pl_ptr + pm, l_i, mask=m_valid)


@triton.jit
def _bw1000_decode_attend_kernel(
    pacc_ptr, pm_ptr, pl_ptr,
    q_ptr,
    kv_ptr,
    pos_ptr,
    rstart_ptr, rlen_ptr, rcum_ptr, rcount_ptr, rtokens_ptr,
    suffix_kv_ptr,
    table_ptr,
    qpos_ptr,
    plen_ptr,
    sm_scale, umax,
    stride_q0, stride_q1,
    stride_kv0, stride_kv1, stride_kv2, stride_kv3,
    stride_p0, stride_p1,
    stride_r0, stride_r1,
    stride_s0, stride_s1, stride_s2, stride_s3, stride_s4,
    stride_pa0, stride_pa1, stride_pa2,
    stride_pm0, stride_pm1,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SUFFIX_SPLITS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    TILE: tl.constexpr,
    MAX_TILES: tl.constexpr,
    BS: tl.constexpr,
):
    """BW1000-safe copy of semblo._decode_attend_kernel.

    Workaround for Hygon Triton 3.3.0 gfx936 MFMA chained-dot bug:
    converting softmax weights `p` (fp32 #mma layout from QK tl.dot) to bf16/fp16
    and feeding directly into PV tl.dot silently miscompiles (cos_sim ~ 0.51).
    Computing PV dot in fp32 (`tl.dot(p, v.to(tl.float32))`) is bit-accurate (cos=1.000000)
    with negligible overhead on bandwidth-bound bs=1 decode.
    """
    kv_head = tl.program_id(0)
    split = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    head = kv_head * G + offs_m
    m_valid = offs_m < G
    q = tl.load(q_ptr + head[:, None] * stride_q0 + offs_d[None, :] * stride_q1,
                mask=m_valid[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    q_pos = tl.load(qpos_ptr).to(tl.int64)
    r_base = kv_head * stride_r0
    if split < NUM_SPLITS:
        offs_n = tl.arange(0, BLOCK_N)
        count = tl.minimum(tl.load(rtokens_ptr + kv_head), umax)
        rcount = tl.load(rcount_ptr + kv_head)
        per_split = tl.cdiv(tl.cdiv(count, BLOCK_N), NUM_SPLITS) * BLOCK_N
        lo_n = split * per_split
        hi_n = tl.minimum(lo_n + per_split, count)
        for n_start in range(lo_n, hi_n, BLOCK_N):
            o = n_start + offs_n
            n_ok = o < hi_n
            lo_r = tl.zeros([BLOCK_N], tl.int32)
            hi_r = tl.zeros([BLOCK_N], tl.int32) + rcount
            for _ in tl.static_range(SEARCH_STEPS):
                mid = (lo_r + hi_r) // 2
                probe = n_ok & (mid < rcount)
                cm = tl.load(rcum_ptr + r_base + mid * stride_r1, mask=probe, other=0)
                right = probe & (cm <= o)
                lo_r = tl.where(right, mid + 1, lo_r)
                hi_r = tl.where(right, hi_r, mid)
            r = tl.maximum(lo_r - 1, 0)
            start = tl.load(rstart_ptr + r_base + r * stride_r1, mask=n_ok, other=0)
            cum = tl.load(rcum_ptr + r_base + r * stride_r1, mask=n_ok, other=0)
            idx = (start + (o - cum)).to(tl.int64)
            k = tl.load(kv_ptr + idx[None, :] * stride_kv1 + kv_head * stride_kv2
                        + offs_d[:, None] * stride_kv3,
                        mask=n_ok[None, :], other=0.0)
            key_pos = tl.load(pos_ptr + kv_head * stride_p0 + idx * stride_p1,
                              mask=n_ok, other=2147483647).to(tl.int64)
            scores = tl.dot(q, k).to(tl.float32) * sm_scale
            keep = n_ok[None, :] & (key_pos[None, :] <= q_pos) & m_valid[:, None]
            scores = tl.where(keep, scores, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
            p = tl.exp(scores - m_safe[:, None])
            p = tl.where(keep, p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(kv_ptr + stride_kv0 + idx[:, None] * stride_kv1 + kv_head * stride_kv2
                        + offs_d[None, :] * stride_kv3,
                        mask=n_ok[:, None], other=0.0)
            acc += tl.dot(p, v.to(tl.float32))
            m_i = m_new
    else:
        offs_t = tl.arange(0, TILE)
        plen = tl.load(plen_ptr).to(tl.int64)
        live_tiles = tl.minimum(tl.maximum((q_pos - plen) // TILE + 1, 1), MAX_TILES)
        s = split - NUM_SPLITS
        per = tl.cdiv(live_tiles, SUFFIX_SPLITS)
        t_lo = s * per
        t_hi = tl.minimum(t_lo + per, live_tiles)
        for t in range(t_lo, t_hi):
            pos = plen + t * TILE + offs_t
            ok = pos <= q_pos
            block = pos // BS
            physical = tl.load(table_ptr + block, mask=ok, other=0).to(tl.int64)
            off = pos - block * BS
            src = physical * stride_s1 + off * stride_s2 + kv_head * stride_s3
            k = tl.load(suffix_kv_ptr + src[None, :] + offs_d[:, None] * stride_s4,
                        mask=ok[None, :], other=0.0)
            scores = tl.dot(q, k).to(tl.float32) * sm_scale
            keep = ok[None, :] & m_valid[:, None]
            scores = tl.where(keep, scores, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
            p = tl.exp(scores - m_safe[:, None])
            p = tl.where(keep, p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(suffix_kv_ptr + stride_s0 + src[:, None] + offs_d[None, :] * stride_s4,
                        mask=ok[:, None], other=0.0)
            acc += tl.dot(p, v.to(tl.float32))
            m_i = m_new
    tl.store(pacc_ptr + head[:, None] * stride_pa0 + split * stride_pa1 + offs_d[None, :] * stride_pa2,
             acc, mask=m_valid[:, None])
    pm = head * stride_pm0 + split * stride_pm1
    tl.store(pm_ptr + pm, m_i, mask=m_valid)
    tl.store(pl_ptr + pm, l_i, mask=m_valid)


try:
    from flash_attn import flash_attn_interface as _hygon_fa_iface
    _HYGON_FA_CUDA = getattr(_hygon_fa_iface, "flash_attn_cuda", None)
except Exception:
    _HYGON_FA_CUDA = None

try:
    _HYGON_FA_PARAMS = set(inspect.signature(_hygon_fa_varlen).parameters.keys())
except (TypeError, ValueError):
    _HYGON_FA_PARAMS = set()
_HYGON_HAS_PAGED_TO_CONTIG = (
    _HYGON_FA_CUDA is not None
    and hasattr(_HYGON_FA_CUDA, "pagedkv_to_contiguouskv")
    and hasattr(_HYGON_FA_CUDA, "varlen_fwd")
)

# Per-(device, dtype, nheads_kv, head_dim) lazy reusable scratchpad for paged->contiguous KV
# Avoids Hygon flash_attn 2.8.4's 256K torch.zeros allocation per call (~256MB memset each!).
_PAGED_KV_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_paged_kv_scratch(
    device: torch.device, dtype: torch.dtype, hkv: int, d: int, needed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, dtype, hkv, d)
    entry = _PAGED_KV_SCRATCH.get(key)
    if entry is None or entry[0].shape[0] < needed:
        # Round up to next 16K multiple to minimize reallocs while staying tight
        alloc = ((needed + 16383) // 16384) * 16384
        kt = torch.empty((alloc, hkv, d), device=device, dtype=dtype)
        vt = torch.empty((alloc, hkv, d), device=device, dtype=dtype)
        _PAGED_KV_SCRATCH[key] = (kt, vt)
        return kt[:needed], vt[:needed]
    return entry[0][:needed], entry[1][:needed]


def _cast_q_to_kv_dtype(q: torch.Tensor, kv_dtype: torch.dtype) -> torch.Tensor:
    if q.dtype == kv_dtype:
        return q
    if kv_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        fmax = float(torch.finfo(kv_dtype).max)
        return q.clamp(-fmax, fmax).to(kv_dtype)
    return q.to(kv_dtype)


@triton.jit
def _mask_empty_k_seqs_kernel(
    out_ptr,
    lse_ptr,
    cu_q_ptr,
    sk_ptr,
    stride_o0,
    stride_o1,
    stride_o2,
    stride_l0,
    stride_l1,
    H: tl.constexpr,
    D: tl.constexpr,
    HAS_LSE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    sk = tl.load(sk_ptr + b)
    if sk != 0:
        return
    q0 = tl.load(cu_q_ptr + b)
    q1 = tl.load(cu_q_ptr + b + 1)
    if q1 <= q0:
        return
    offs_d = tl.arange(0, BLOCK_D)
    m_d = offs_d < D
    z = tl.zeros([BLOCK_D], dtype=tl.float32)
    for row in range(q0, q1):
        for h in range(H):
            tl.store(
                out_ptr + row * stride_o0 + h * stride_o1 + offs_d * stride_o2,
                z,
                mask=m_d,
            )
            if HAS_LSE:
                tl.store(lse_ptr + h * stride_l0 + row * stride_l1, float("-inf"))


def _apply_empty_k_mask(
    out: torch.Tensor,
    lse: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    sk: torch.Tensor,
) -> None:
    bs = int(sk.numel())
    if bs == 0:
        return
    H = int(out.shape[1])
    D = int(out.shape[2])
    BLOCK_D = triton.next_power_of_2(D)
    has_lse = lse is not None
    _mask_empty_k_seqs_kernel[(bs,)](
        out,
        lse if has_lse else out,
        cu_seqlens_q,
        sk,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0) if has_lse else 0,
        lse.stride(1) if has_lse else 0,
        H=H,
        D=D,
        HAS_LSE=has_lse,
        BLOCK_D=BLOCK_D,
        num_stages=1,
    )


def hcu_flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_q: int,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_k: int,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size=(-1, -1),
    softcap: float = 0.0,
    alibi_slopes=None,
    deterministic: bool = False,
    return_softmax_lse: bool = False,
    block_table: torch.Tensor | None = None,
    fa_version: int = 2,
    num_splits: int = 0,
    **kwargs,
):
    """HCU FlashAttention varlen/paged-KV shim for CSB `kv_outer` prefill."""
    del fa_version, num_splits, kwargs

    if window_size is None:
        window_size = (-1, -1)
    elif isinstance(window_size, list):
        window_size = (int(window_size[0]), int(window_size[1]))

    q_in = _cast_q_to_kv_dtype(q, k.dtype)
    scale = float(softmax_scale) if softmax_scale is not None else float(q.shape[-1] ** -0.5)

    # FAST PATH (Hygon flash_attn 2.8.4 / dtk26041):
    # Bypass flash_attn_interface.py's 256K torch.zeros allocation & host syncs by
    # using a reusable torch.empty scratchpad + direct pagedkv_to_contiguouskv + varlen_fwd.
    if (
        block_table is not None
        and _HYGON_HAS_PAGED_TO_CONTIG
        and k.ndim == 4
        and k.shape[1] == 64
        and q.shape[-1] == v.shape[-1]
        and k.dtype in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
    ):
        bs = int(cu_seqlens_q.shape[0]) - 1
        hkv = int(k.shape[2])
        head_dim = int(q.shape[-1])
        if seqused_k is not None:
            sk = seqused_k.to(torch.int32)
        elif cu_seqlens_k is not None:
            sk = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int32)
        else:
            raise ValueError("Either cu_seqlens_k or seqused_k must be provided")

        # Hygon flash_attn 2.8.4 VMFaults in flash_fwd_kernel_16x64_prefetch when sk==0.
        # Clamp to >=1 on valid page 0; branchless GPU mask below restores out=0, lse=-inf.
        sk_safe = sk.clamp(min=1)
        bt_safe = block_table.clamp(min=0, max=max(int(k.shape[0]) - 1, 0))
        max_k_safe = max(int(max_seqlen_k), 1)

        # Size scratchpad from host upper bound (ZERO GPU sync!) unless very large.
        cap_host = bs * max_k_safe
        if cap_host > 524288:
            cap_needed = max(int(sk_safe.sum().item()), 1)
        else:
            cap_needed = max(cap_host, 1)

        kt, vt = _get_paged_kv_scratch(q.device, k.dtype, hkv, head_dim, cap_needed)
        cu_k_out = torch.empty_like(cu_seqlens_q)
        # pa_layout=2 is BSHD (num_blocks, block_size, nheads_kv, head_dim)
        _HYGON_FA_CUDA.pagedkv_to_contiguouskv(
            kt, vt, k, v, bt_safe, sk_safe, cu_k_out, max_k_safe, 2
        )
        out, _, _, _, _, lse, _, _ = _HYGON_FA_CUDA.varlen_fwd(
            q_in,
            kt,
            vt,
            None,
            cu_seqlens_q,
            cu_k_out,
            None,
            None,
            None,
            alibi_slopes,
            int(max_seqlen_q),
            max_k_safe,
            0.0,
            scale,
            False,
            causal,
            int(window_size[0]),
            int(window_size[1]),
            float(softcap),
            False,
            None,
            None,
            None,
            None,
            None,
        )
        # Zero-sync early-exit Triton mask for empty sequences (1us when none empty!)
        if seqused_k is not None:
            _apply_empty_k_mask(out, lse if return_softmax_lse else None, cu_seqlens_q, sk)
        return (out, lse) if return_softmax_lse else out

    # Non-paged (local_kv / dense) or legacy flash_attn 2.8.3 fallback path
    if cu_seqlens_k is None:
        if seqused_k is None:
            raise ValueError("Either cu_seqlens_k or seqused_k must be provided")
        cu_seqlens_k = torch.empty(
            seqused_k.numel() + 1, dtype=torch.int32, device=seqused_k.device
        )
        cu_seqlens_k[:1].zero_()
        torch.cumsum(seqused_k.to(torch.int32), 0, out=cu_seqlens_k[1:])

    _fa_max_q = int(max_seqlen_q)
    _fa_max_k = int(max_seqlen_k)
    _fa_bt = block_table
    _fa_kwargs = dict(
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_softmax_lse,
    )
    _clamped_sk = None
    if block_table is not None and "seqused_k" in _HYGON_FA_PARAMS:
        _sk = (
            seqused_k
            if seqused_k is not None
            else (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int32)
        )
        _clamped_sk = _sk
        _fa_kwargs["seqused_k"] = _sk.clamp(min=1)
        _fa_bt = block_table.clamp(min=0, max=max(int(k.shape[0]) - 1, 0))
        _fa_max_k = max(_fa_max_k, 1)
    if block_table is not None and "return_softmax_lse" in _HYGON_FA_PARAMS:
        _fa_kwargs["return_softmax_lse"] = return_softmax_lse
        if return_softmax_lse and _fa_max_q < 16:
            _fa_max_q = 16
    _fa_kwargs["block_table"] = _fa_bt

    res = _hygon_fa_varlen(
        q_in,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        _fa_max_q,
        _fa_max_k,
        **_fa_kwargs,
    )
    if not return_softmax_lse:
        if _clamped_sk is not None:
            _apply_empty_k_mask(res, None, cu_seqlens_q, _clamped_sk)
        return res

    out, lse = res[0], res[1]
    _mask_sk = seqused_k.to(torch.int32) if seqused_k is not None else _clamped_sk
    if _mask_sk is not None:
        _apply_empty_k_mask(out, lse, cu_seqlens_q, _mask_sk)
    return out, lse



def configure_hcu_triton_env() -> None:
    """Set HCU-safe Triton environment defaults without monkey-patching host modules."""
    os.environ.setdefault("TRITON_MOVE_LOAD_TOFRONT_DOT", "0")


def hcu_fused_decode_run(
    q_post: torch.Tensor,          # [Hq, D] bf16
    q_pre: torch.Tensor,           # [1, Hq, D] bf16
    k_post: torch.Tensor | None,   # [Hkv, D] bf16
    v_post: torch.Tensor | None,   # [Hkv, D] bf16
    packed_kv: torch.Tensor,       # [2, W, Hkv, D] bf16
    posting: torch.Tensor,         # [Hkv, W] int32
    codebooks: torch.Tensor,       # [Hkv, 2, C, D//2] bf16
    sizes: torch.Tensor,           # [Hkv, C] int32
    indptr: torch.Tensor,          # [Hkv, C+1] int32
    suffix_kv: torch.Tensor,       # [2, NBLK, BS, Hkv, D] bf16
    suffix_table: torch.Tensor,    # [1, TABLE] int32
    pos32: torch.Tensor,           # [1] int32
    plen32: torch.Tensor,          # [1] int32
    ws,                            # FusedDecodeWorkspace
    out: torch.Tensor,             # [Hq, D] bf16
    *,
    temperature: float = 0.1,
    beta: float = 0.25,
    target_tokens: int = 2048,
    sm_scale: float,
    block_n: int = 64,
    num_stages: int = 1,
    num_warps: int = 4,
    bs_suf: int = 256,
    tile: int = 16,
    max_tiles: int = 64,
    iters: int = 16,
) -> torch.Tensor:
    """Run CSB's 4-kernel fused decode step with BW1000 64 KB LDS-safe launch params."""
    from hcu_sglang.layers.attention.csb._semblo.trivial_router import trivial_router_vectors
    from hcu_sglang.layers.attention.csb._semblo.fused_decode import (
        _suffix_write_kernel,
        _decode_select_kernel,
        _decode_merge_kernel,
        _pow2_at_least,
    )

    hq, d = q_post.shape
    hkv, _, c, df = codebooks.shape
    g = hq // hkv
    splits = ws.num_splits
    suffix_splits = ws.suffix_splits

    if k_post is not None and v_post is not None:
        _suffix_write_kernel[(1,)](
            suffix_kv, suffix_table, pos32, k_post, v_post,
            suffix_kv.stride(0), suffix_kv.stride(1), suffix_kv.stride(2), suffix_kv.stride(3),
            k_post.stride(0),
            HKV=hkv, D=d, BS=bs_suf, num_warps=1,
        )

    trivial_router_vectors(q_pre, 1, out=ws.vectors.view(1, hq, d))
    q5 = ws.vectors.view(hkv, g, 2, df)
    tile_c = min(c, 128)
    _decode_select_kernel[(hkv,)](
        ws.rstart, ws.rlen, ws.rcum, ws.rcount, ws.rtokens, ws.prob_ws,
        q5, codebooks, sizes, indptr,
        1.0 / float(temperature), float(beta), int(target_tokens), 0,
        q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
        codebooks.stride(0), codebooks.stride(1), codebooks.stride(2), codebooks.stride(3),
        sizes.stride(0), sizes.stride(1), indptr.stride(0), indptr.stride(1),
        ws.rstart.stride(0), ws.rstart.stride(1),
        T=g, ROWS=_pow2_at_least(g, 16), C=c, DF=df, TILE_C=tile_c, ITERS=iters,
        num_warps=4, num_stages=1,
    )
    attend_kernel = (
        _bw1000_decode_attend_fp8_kernel
        if packed_kv.dtype == torch.float8_e5m2
        else _bw1000_decode_attend_kernel
    )
    attend_kernel[(hkv, splits + suffix_splits)](
        ws.pacc, ws.pm, ws.pl, q_post, packed_kv, posting,
        ws.rstart, ws.rlen, ws.rcum, ws.rcount, ws.rtokens,
        suffix_kv, suffix_table, pos32, plen32,
        float(sm_scale), int(posting.shape[1]),
        q_post.stride(0), q_post.stride(1),
        packed_kv.stride(0), packed_kv.stride(1), packed_kv.stride(2), packed_kv.stride(3),
        posting.stride(0), posting.stride(1),
        ws.rstart.stride(0), ws.rstart.stride(1),
        suffix_kv.stride(0), suffix_kv.stride(1), suffix_kv.stride(2), suffix_kv.stride(3), suffix_kv.stride(4),
        ws.pacc.stride(0), ws.pacc.stride(1), ws.pacc.stride(2),
        ws.pm.stride(0), ws.pm.stride(1),
        G=g, BLOCK_M=_pow2_at_least(g, 16), D=d, BLOCK_N=block_n,
        NUM_SPLITS=splits, SUFFIX_SPLITS=suffix_splits,
        SEARCH_STEPS=max(1, int(c).bit_length()), TILE=tile, MAX_TILES=max_tiles, BS=bs_suf,
        num_warps=num_warps, num_stages=num_stages,
    )
    _decode_merge_kernel[(hq,)](
        out, ws.pacc, ws.pm, ws.pl,
        out.stride(0), out.stride(1),
        ws.pacc.stride(0), ws.pacc.stride(1), ws.pacc.stride(2),
        ws.pm.stride(0), ws.pm.stride(1),
        D=d, S=splits + suffix_splits, S_PAD=_pow2_at_least(splits + suffix_splits, 2),
        num_warps=4,
    )
    return out


def hcu_fused_decode_run_graph(
    q_post: torch.Tensor,          # [Hq, D] bf16 (contiguous)
    q_pre: torch.Tensor,           # [1, Hq, D] bf16 (contiguous)
    k_post: torch.Tensor,          # [Hkv, D] bf16 (contiguous)
    v_post: torch.Tensor,          # [Hkv, D] bf16 (contiguous)
    packed_kv: torch.Tensor,       # [2, W_max, Hkv, D] bf16 (static address)
    posting: torch.Tensor,         # [Hkv, W_max] int32 (static address)
    codebooks: torch.Tensor,       # [Hkv, 2, C, D//2] bf16 (static address)
    sizes: torch.Tensor,           # [Hkv, C] int32 (static address)
    indptr: torch.Tensor,          # [Hkv, C+1] int32 (static address)
    suffix_kv: torch.Tensor,       # [2, NBLK, BS, Hkv, D] bf16 (static address)
    suffix_table: torch.Tensor,    # [1, TABLE_MAX] int32 (static address)
    pos32: torch.Tensor,           # [1] int32 (static address)
    plen32: torch.Tensor,          # [1] int32 (static address)
    target_tokens32: torch.Tensor, # [1] int32 (static address)
    sink32: torch.Tensor,          # [1] int32 (static address)
    ws,                            # FusedDecodeWorkspace (static address)
    out: torch.Tensor,             # [Hq, D] bf16 (static address)
    *,
    temperature: float = 0.1,
    beta: float = 0.25,
    sm_scale: float,
    block_n: int = 32,
    num_stages: int = 1,
    num_warps: int = 4,
    bs_suf: int = 64,
    tile: int = 16,
    max_tiles: int = 256,
    iters: int = 16,
) -> torch.Tensor:
    """HIP-Graph-safe 4-kernel CSB fused decode (zero host syncs, zero allocations).

    Uses `_bw1000_decode_select_fused_norm_kernel` (fusing `trivial_router_vectors`
    into cluster selection) and automatically dispatches `_bw1000_decode_attend_fp8_kernel`
    for `float8_e5m2` `packed_kv` or `_bw1000_decode_attend_kernel` for `bfloat16`.
    """
    from hcu_sglang.layers.attention.csb._semblo.fused_decode import (
        _suffix_write_kernel,
        _decode_merge_kernel,
        _pow2_at_least,
    )

    hq, d = q_post.shape
    hkv, _, c, df = codebooks.shape
    g = hq // hkv
    splits = ws.num_splits
    suffix_splits = ws.suffix_splits
    q_raw = q_pre.view(hq, d)

    _suffix_write_kernel[(1,)](
        suffix_kv, suffix_table, pos32, k_post, v_post,
        suffix_kv.stride(0), suffix_kv.stride(1), suffix_kv.stride(2), suffix_kv.stride(3),
        k_post.stride(0),
        HKV=hkv, D=d, BS=bs_suf, num_warps=1,
    )

    tile_c = min(c, 128)
    _bw1000_decode_select_fused_norm_kernel[(hkv,)](
        ws.rstart, ws.rlen, ws.rcum, ws.rcount, ws.rtokens, ws.prob_ws,
        q_raw, codebooks, sizes, indptr,
        target_tokens32, sink32,
        1.0 / float(temperature), float(beta),
        q_raw.stride(0), q_raw.stride(1),
        codebooks.stride(0), codebooks.stride(1), codebooks.stride(2), codebooks.stride(3),
        sizes.stride(0), sizes.stride(1), indptr.stride(0), indptr.stride(1),
        ws.rstart.stride(0), ws.rstart.stride(1),
        T=g, ROWS=_pow2_at_least(g, 16), C=c, DF=df, TILE_C=tile_c, ITERS=iters,
        num_warps=4, num_stages=1,
    )
    attend_kernel = (
        _bw1000_decode_attend_fp8_kernel
        if packed_kv.dtype == torch.float8_e5m2
        else _bw1000_decode_attend_kernel
    )
    attend_kernel[(hkv, splits + suffix_splits)](
        ws.pacc, ws.pm, ws.pl, q_post, packed_kv, posting,
        ws.rstart, ws.rlen, ws.rcum, ws.rcount, ws.rtokens,
        suffix_kv, suffix_table, pos32, plen32,
        float(sm_scale), int(posting.shape[1]),
        q_post.stride(0), q_post.stride(1),
        packed_kv.stride(0), packed_kv.stride(1), packed_kv.stride(2), packed_kv.stride(3),
        posting.stride(0), posting.stride(1),
        ws.rstart.stride(0), ws.rstart.stride(1),
        suffix_kv.stride(0), suffix_kv.stride(1), suffix_kv.stride(2), suffix_kv.stride(3), suffix_kv.stride(4),
        ws.pacc.stride(0), ws.pacc.stride(1), ws.pacc.stride(2),
        ws.pm.stride(0), ws.pm.stride(1),
        G=g, BLOCK_M=_pow2_at_least(g, 16), D=d, BLOCK_N=block_n,
        NUM_SPLITS=splits, SUFFIX_SPLITS=suffix_splits,
        SEARCH_STEPS=max(1, int(c).bit_length()), TILE=tile, MAX_TILES=max_tiles, BS=bs_suf,
        num_warps=num_warps, num_stages=num_stages,
    )
    _decode_merge_kernel[(hq,)](
        out, ws.pacc, ws.pm, ws.pl,
        out.stride(0), out.stride(1),
        ws.pacc.stride(0), ws.pacc.stride(1), ws.pacc.stride(2),
        ws.pm.stride(0), ws.pm.stride(1),
        D=d, S=splits + suffix_splits, S_PAD=_pow2_at_least(splits + suffix_splits, 2),
        num_warps=4,
    )
    return out
