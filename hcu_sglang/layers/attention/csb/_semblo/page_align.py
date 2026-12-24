# Copyright (c) 2026, Preferred Networks, Inc.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os

import torch

_PACK_ALIGN = 256


def _page_align_order(order, counts, positions, align):
    """Pad each bucket's slice so buckets START on a page boundary.

    The FA3 body reads whole pages, and a page straddling a bucket boundary
    would drag in tokens at arbitrary positions -- including future ones -- so
    fa3_pages.py drops any straddling page.  With unaligned starts that costs
    each bucket BOTH its leading and its trailing fragment, about `align`
    tokens; aligning the starts removes the leading one and halves the loss.

    `counts` (the true, unpadded sizes) is left alone, so the padding rows sit
    outside every bucket's [start, start + size) and no reader can name them.
    They still need a valid entry in the posting list, since pack_prompt_kv
    gathers through it, so they repeat row 0 -- whose K/V is then never read.

    Returns (padded order, padded indptr, position -> padded row).
    """
    device = order.device
    length = int(order.numel())
    counts64 = counts.to(torch.int64)
    padded = ((counts64 + align - 1) // align) * align
    zero = counts64.new_zeros(1)
    ip_orig = torch.cat([zero, counts64.cumsum(0)])
    ip_pad = torch.cat([zero, padded.cumsum(0)])
    total = int(ip_pad[-1])
    ar = torch.arange(total, device=device)
    bucket = torch.searchsorted(ip_pad, ar, right=True) - 1
    off = ar - ip_pad[bucket]
    real = off < counts64[bucket]
    src = (ip_orig[bucket] + off).clamp_max(length - 1)
    new_order = torch.where(real, order[src], order[0])
    # position -> padded row, built from the REAL rows only: the padding rows
    # repeat row 0, so scattering the padded list would overwrite that
    # position's true mapping
    bucket_of_row = torch.searchsorted(ip_orig, torch.arange(length,
                                                             device=device),
                                       right=True) - 1
    padded_row = (torch.arange(length, device=device)
                  + (ip_pad[bucket_of_row] - ip_orig[bucket_of_row]))
    inverse = torch.zeros(length, dtype=torch.int32, device=device)
    inverse[positions[order].long()] = padded_row.to(torch.int32)
    return new_order, ip_pad.to(torch.int32), inverse


def _fitted_sink_tokens() -> int:
    """SEMBLO_SINK_TOKENS for the fitted partition, whose cluster 0 is the sink (state._build_flat).

    0 when unset or when the fixed-block partition handles it in torch_select."""
    sink = int(os.environ.get("SEMBLO_SINK_TOKENS", "0") or "0")
    if sink <= 0 or int(os.environ.get("SEMBLO_BLOCK_TOKENS", "0") or "0") > 0:
        return 0
    return sink
