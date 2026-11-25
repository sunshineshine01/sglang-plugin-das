"""MiniMax-H3 quantization helpers for HCU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import is_hcu

_FP8_E4M3_MAX = 448.0


@triton.jit
def _headwise_amax_fp8(
    X,
    AMAX,
    M,
    stride_xm,
    stride_xh,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)  # token block
    h = tl.program_id(1)  # head
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs = rows[:, None] * stride_xm + h * stride_xh + tl.arange(0, D)[None, :]
    x = tl.load(X + offs, mask=rows[:, None] < M, other=0.0).to(tl.float32)
    tl.atomic_max(AMAX + h, tl.max(tl.abs(x)))


@triton.jit
def _headwise_quant_fp8(
    X,
    Q,
    AMAX,
    SCALE,
    DESCALE,
    M,
    B,
    stride_xm,
    stride_xh,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)  # token block
    h = tl.program_id(1)  # head
    scale = tl.maximum(tl.load(AMAX + h), 1.0e-12) * (1.0 / 448.0)
    if pid == 0:
        tl.store(SCALE + h, scale)
        for b in range(0, B):
            tl.store(DESCALE + b * H + h, scale)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs = rows[:, None] * stride_xm + h * stride_xh + tl.arange(0, D)[None, :]
    x = tl.load(X + offs, mask=rows[:, None] < M, other=0.0).to(tl.float32)
    qv = x * (1.0 / scale)
    qv = tl.minimum(tl.maximum(qv, -448.0), 448.0).to(tl.float8e4nv)
    out_offs = rows[:, None] * (H * D) + h * D + tl.arange(0, D)[None, :]
    tl.store(Q + out_offs, qv, mask=rows[:, None] < M)


def _headwise_quant_block_supported(t):
    """Fused headwise fp8 quant applies to GPU strided BF16/FP16 [M, H, D]
    views (arbitrary row/head strides, dense head_dim, power-of-two D, M>0)."""
    return (
        t.ndim == 3
        and t.layout == torch.strided
        and t.dtype in (torch.bfloat16, torch.float16)
        and t.is_cuda
        and t.shape[0] > 0
        and t.shape[1] > 0
        and t.stride(2) == 1
        and t.stride(0) >= 0
        and t.stride(1) >= 0
        and triton.next_power_of_2(t.shape[2]) == t.shape[2]
    )


def headwise_quantize_fp8(t, batch_size):
    """Headwise fp8 (e4m3) quantization for packed varlen attention Q/K/V.

    Each head gets its own dynamic scale (per-head amax / 448) and the result
    matches the (batch_size, num_heads) fp32 descale layout the flash-attn fp8
    kernels consume. Two fused kernels (block-wise amax reduction + quantize)
    replace the abs/amax/mul/cast Torch chain, halving the activation traffic
    of the quantize step. Returns (None, None) for unsupported layouts so the
    caller can fall back to the plain Torch path.
    """
    if not _headwise_quant_block_supported(t):
        return None, None
    m, h, d = t.shape
    amax = torch.zeros((h,), device=t.device, dtype=torch.float32)
    scale = torch.empty((h,), device=t.device, dtype=torch.float32)
    descale = torch.empty((batch_size, h), device=t.device, dtype=torch.float32)
    q = torch.empty((m, h, d), device=t.device, dtype=torch.float8_e4m3fn)
    BLOCK_M = 128
    grid = (triton.cdiv(m, BLOCK_M), h)
    _headwise_amax_fp8[grid](
        t, amax, m, t.stride(0), t.stride(1), D=d, BLOCK_M=BLOCK_M, num_warps=8
    )
    _headwise_quant_fp8[grid](
        t,
        q,
        amax,
        scale,
        descale,
        m,
        batch_size,
        t.stride(0),
        t.stride(1),
        H=h,
        D=d,
        BLOCK_M=BLOCK_M,
        num_warps=8,
    )
    return q, descale


def _quantize_varlen_qkv_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Quantize packed Q/K/V to fp8 (e4m3) for the varlen flash-attention kernel.

    The flash_attn_varlen_func kernel computes attention in fp8 when Q/K/V
    arrive as e4m3, applying the fp32 descale factors of shape
    (batch_size, num_heads) inside the kernel; the output stays bf16. The
    fused headwise Triton path (per-head dynamic scale, two kernels) is used
    whenever the layout allows, with the Torch per-tensor path as fallback.
    Everything stays on-device (no host sync), so this is safe to run inside
    the eager attention break point of the breakable CUDA graph.
    """
    batch_size = cu_seqlens.shape[0] - 1

    tensors = []
    for t in (q, k, v):
        t_fp8, descale = headwise_quantize_fp8(t, batch_size)
        if t_fp8 is None:
            return _quantize_varlen_qkv_fp8_torch(q, k, v, cu_seqlens)
        tensors.append((t_fp8, descale))
    q_fp8, q_descale = tensors[0]
    k_fp8, k_descale = tensors[1]
    v_fp8, v_descale = tensors[2]
    return q_fp8, k_fp8, v_fp8, q_descale, k_descale, v_descale


def _quantize_varlen_qkv_fp8_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Per-tensor fp8 quantization fallback (abs/amax/mul/cast Torch chain)."""
    batch_size = cu_seqlens.shape[0] - 1
    num_heads = q.shape[1]

    def _quantize(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = t.abs().amax().to(torch.float32).clamp_(min=1e-6) / _FP8_E4M3_MAX
        t_fp8 = (t * (1.0 / scale)).to(torch.float8_e4m3fn)
        descale = scale.reshape(1, 1).expand(batch_size, num_heads).contiguous()
        return t_fp8, descale

    q_fp8, q_descale = _quantize(q)
    k_fp8, k_descale = _quantize(k)
    v_fp8, v_descale = _quantize(v)
    return q_fp8, k_fp8, v_fp8, q_descale, k_descale, v_descale


# B bounds one row's Triton reduction footprint; it is not a measured register limit.
MAX_ROW_QUANT_BLOCK_SIZE = 16384
MAX_ROW_QUANT_LINEAR_OFFSET = (1 << 31) - 1


def _row_quant_block_size(x, precision):
    """Return a supported block size, or None for the existing Torch fallback.

    Inputs may have a larger/zero row stride; only the last dimension must be
    contiguous. No copies, padding of K, or activation-dependent decisions occur.
    """
    if precision == "int8":
        dtypes = (torch.bfloat16,)
    elif precision == "fp8":
        dtypes = (torch.bfloat16, torch.float16)
    else:
        raise ValueError("Unsupported row-quant precision")
    if (
        x.ndim != 2
        or x.layout != torch.strided
        or x.dtype not in dtypes
        or not x.is_cuda
        or x.stride(1) != 1
        or x.stride(0) < 0
    ):
        return None
    m, k = x.shape
    if m < 1 or k < 1:
        return None
    padded_m = max(32 if precision == "int8" else 16, ((m + 15) // 16) * 16)
    if (m - 1) * x.stride(0) + k - 1 > MAX_ROW_QUANT_LINEAR_OFFSET:
        return None
    if padded_m * k - 1 > MAX_ROW_QUANT_LINEAR_OFFSET:
        return None
    block_size = triton.next_power_of_2(k)
    return block_size if block_size <= MAX_ROW_QUANT_BLOCK_SIZE else None


def _quant_module():
    from sglang.multimodal_gen.runtime.layers.quantization import minimax_h3_quant

    return minimax_h3_quant


def around_quant_rows(original, x):
    """Per-token absmax/127, ties-to-even; pad M for _int_mm, not K."""
    if not is_hcu():
        return original(x)
    block_size = _row_quant_block_size(x, "int8")
    if block_size is None:
        raise ValueError(
            "Expected GPU strided BF16 [M,K], M>0, stride(-1)=1, nextpow2(K)<=16384"
        )
    m, k = x.shape
    padded_m = max(32, triton.cdiv(m, 16) * 16)
    q = torch.empty((padded_m, k), device=x.device, dtype=torch.int8)
    scale = torch.empty((padded_m, 1), device=x.device, dtype=torch.float32)
    mod = _quant_module()
    mod._quant_rows[(padded_m,)](
        x,
        q,
        scale,
        m,
        k,
        x.stride(0),
        block_size,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, scale


def around_linear(original, x, qw, sw, bias=None, *, mode="both", chunk=4096):
    """Dynamic per-token quantization, INT8 GEMM, and ordered FP32 epilogue."""
    if not is_hcu():
        return original(x, qw, sw, bias, mode=mode, chunk=chunk)
    if mode not in ("reference", "epilogue", "both"):
        raise ValueError(mode)
    if (
        x.ndim != 2
        or x.layout != torch.strided
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
    ):
        raise ValueError("Expected BF16 [M,K] with contiguous last dimension")
    if not x.is_cuda or qw.device != x.device or sw.device != x.device:
        raise ValueError("Expected one GPU")
    if (
        qw.dtype != torch.int8
        or not qw.is_contiguous()
        or sw.dtype != torch.float32
        or not sw.is_contiguous()
    ):
        raise ValueError("Expected contiguous INT8 weights and FP32 scales")
    m, k = x.shape
    if (
        qw.ndim != 2
        or qw.shape[1] != k
        or k <= 16
        or k % 16
        or qw.shape[0] <= 16
        or qw.shape[0] % 8
        or sw.numel() != qw.shape[0]
    ):
        raise ValueError("Unsupported _int_mm dimensions or scale shape")
    if m < 1 or chunk < 16 or chunk % 16:
        raise ValueError("Expected M>0 and chunk a positive multiple of 16")
    mod = _quant_module()
    out = torch.empty((m, qw.shape[0]), device=x.device, dtype=x.dtype)
    for lo in range(0, m, chunk):
        part = x[lo : lo + chunk]
        if mode == "both" and _row_quant_block_size(part, "int8") is not None:
            qx, sx = mod.quant_rows(part)
        else:
            r = part.float()
            sx = r.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
            qx = (r / sx).round().clamp_(-127, 127).to(torch.int8)
            padding = max(32, triton.cdiv(len(part), 16) * 16) - len(part)
            if padding:
                qx = torch.nn.functional.pad(qx, (0, 0, 0, padding))
        acc = torch._int_mm(qx.contiguous(), qw.t())
        if mode == "reference":
            y = acc[: len(part)].float().mul_(sx[: len(part)]).mul_(sw.reshape(1, -1))
            if bias is not None:
                y.add_(bias)
            out[lo : lo + len(part)] = y.to(x.dtype)
        else:
            mod.restore_output(acc, sx, sw, out[lo : lo + len(part)], bias)
    return out


def around_quant_rows_fp8(original, x):
    if not is_hcu():
        return original(x)
    block_size = _row_quant_block_size(x, "fp8")
    if block_size is None:
        raise ValueError(
            "Expected GPU strided BF16/FP16 [M,K], M>0, stride(-1)=1, nextpow2(K)<=16384"
        )
    m, k = x.shape
    padded_m = max(16, triton.cdiv(m, 16) * 16)
    q = torch.empty((padded_m, k), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((padded_m, 1), device=x.device, dtype=torch.float32)
    mod = _quant_module()
    mod._quant_rows_fp8[(padded_m,)](
        x,
        q,
        scale,
        m,
        k,
        x.stride(0),
        block_size,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, scale


def around_linear_fp8(original, x, weight, scale, bias=None, *, fused=True):
    """Optimized full-row GEMM or the chunked, unfused W8A8 reference path."""
    if not is_hcu():
        return original(x, weight, scale, bias, fused=fused)
    if (
        x.ndim != 2
        or x.layout != torch.strided
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.stride(1) != 1
    ):
        raise ValueError("Expected BF16/FP16 [M,K] with contiguous last dimension")
    if not x.is_cuda or weight.device != x.device or scale.device != x.device:
        raise ValueError("Expected one GPU")
    m, k = x.shape
    if (
        m < 1
        or k < 16
        or k % 16
        or weight.ndim != 2
        or weight.shape[1] != k
        or weight.shape[0] < 16
        or weight.shape[0] % 16
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or scale.dtype != torch.float32
        or scale.shape != (weight.shape[0], 1)
        or not scale.is_contiguous()
    ):
        raise ValueError("Unsupported FP8 GEMM weight, scale, or dimensions")
    if bias is not None and (
        bias.device != x.device
        or bias.shape != (weight.shape[0],)
        or bias.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        raise ValueError("Expected a BF16/FP16/FP32 bias vector on the same GPU")
    out = torch.empty((m, weight.shape[0]), device=x.device, dtype=x.dtype)
    weight_t, scale_w = weight.t(), scale.t()
    chunk = m if fused else 4096
    mod = _quant_module()
    for start in range(0, m, chunk):
        part = x[start : start + chunk]
        count = part.shape[0]
        if fused and _row_quant_block_size(part, "fp8") is not None:
            qx, scale_x = mod.quant_rows_fp8(part)
        else:
            r = part.float()
            scale_x = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
            qx = (r / scale_x).clamp_(-448, 448).to(torch.float8_e4m3fn)
            padding = (-count) % 16
            if padding:
                padded = torch.zeros(
                    (count + padding, k), device=x.device, dtype=x.dtype
                ).to(qx.dtype)
                padded[:count] = qx
                qx = padded
                scale_x = torch.nn.functional.pad(scale_x, (0, 0, 0, padding), value=1)
        target = out[start : start + count]
        if x.dtype == torch.float16:
            # HCU hipBLASLt rowwise _scaled_mm only accepts BF16 output.
            # Preserve FP16 rounding using the existing Triton scaled GEMM.
            from sglang.kernels.ops.quantization.fp8_kernel import (
                vllm_triton_scaled_mm_fp8,
            )

            y = vllm_triton_scaled_mm_fp8(
                qx.contiguous(), weight_t, scale_x, scale, torch.float16
            )[:count]
            if bias is not None:
                y = y + bias
            target.copy_(y)
        elif fused and qx.shape[0] == count:
            torch.ops.aten._scaled_mm.out(
                qx.contiguous(),
                weight_t,
                scale_x,
                scale_w,
                None,
                None,
                x.dtype,
                False,
                out=target,
            )
            if bias is not None:
                target.add_(bias)
        else:
            y = torch._scaled_mm(
                qx.contiguous(),
                weight_t,
                scale_a=scale_x,
                scale_b=scale_w,
                out_dtype=x.dtype,
                use_fast_accum=False,
            )[:count]
            if bias is not None:
                y = y + bias
            target.copy_(y)
    return out


def register_hooks(registry=None) -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        HookRegistry = registry

    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.quantization."
        "minimax_h3_quant.linear",
        around_linear,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.quantization."
        "minimax_h3_quant.linear_fp8",
        around_linear_fp8,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.quantization."
        "minimax_h3_quant.quant_rows",
        around_quant_rows,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.quantization."
        "minimax_h3_quant.quant_rows_fp8",
        around_quant_rows_fp8,
        HookType.AROUND,
    )
