import torch
from .minimax_h3_runtime import active, hit

_LENGTHS = {4720: 37760, 9184: 73436}


def around_attention(original, attention, q, k, v, **kw):
    if not active("sparge"):
        return original(attention, q, k, v, **kw)
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3
    m = q.shape[0]
    n = _LENGTHS.get(m)
    t = 8 * m
    if not (n and kw.get("ulysses_active") and not kw.get("ring_active")
            and kw.get("gate_compress") is None
            and kw.get("subblock_sparse_query_block_mask") is None
            and kw.get("cu_seqlens_host") == (0, n, t)
            and kw["cu_seqlens"].numel() == 3 and kw.get("max_seqlen") in (n, t)
            and all(z.is_cuda and z.device == q.device and z.dtype == torch.bfloat16
                    and z.shape == (m, 56, 128) for z in (q, k, v))
            and not h3.is_in_breakable_cuda_graph() and not torch.cuda.is_current_stream_capturing()):
        return original(attention, q, k, v, **kw)
    h3._minimax_h3_bind_attention_backend(attention, q.dtype)
    if attention._attention_backend_enum not in (h3.AttentionBackendEnum.FA, h3.AttentionBackendEnum.FA2):
        return original(attention, q, k, v, **kw)
    from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda
    from flash_attn import flash_attn_func
    parts = h3._usp_input_all_to_all_packed_qkv(q, k, v)
    if any(z.shape != (t, 7, 128) for z in parts):
        raise RuntimeError("Unexpected H3 Ulysses tensor shape")
    result = spas_sage2_attn_meansim_topk_cuda(
        *(z[:n].contiguous()[None] for z in parts), topk=0.5,
        tensor_layout="NHD", precision="int8")[0]
    if n < t:
        tail = flash_attn_func(*(z[n:].contiguous()[None] for z in parts), causal=False)[0]
        result = torch.cat((result, tail), dim=0)
    if result.shape != parts[0].shape or result.dtype != q.dtype or result.device != q.device:
        raise RuntimeError("Invalid H3 sparse attention output")
    hit("sparge")
    return h3._usp_output_all_to_all(result[None], head_dim=2)[0]
