import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch
from .minimax_h3_runtime import active, hit


@lru_cache(maxsize=1)
def library():
    lib = ct.CDLL(str(Path(__file__).resolve().parent / "_gfx938/qk.so"))
    lib.launch.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 3
    lib.launch.restype = ct.c_int
    return lib


def around_qk(original, q, k, q_norm, k_norm, head_dim, cos_sin_cache, positions, rotary_emb):
    def fallback():
        return original(q, k, q_norm, k_norm, head_dim, cos_sin_cache, positions, rotary_emb)
    if not active("qk"):
        return fallback()
    from .qknorm_rope import _H3_PACKED_V
    v = _H3_PACKED_V.get()
    m = q.shape[0]
    if not (v is not None and m in (4720, 9184) and head_dim == 128
            and q.is_cuda and q_norm.eps == k_norm.eps == 1e-5
            and all(z.shape == (m, 56, 128) and z.stride() == (21504, 128, 1) for z in (q, k, v))
            and k.data_ptr() - q.data_ptr() == v.data_ptr() - k.data_ptr() == 14336
            and q.untyped_storage().data_ptr() == k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
            and cos_sin_cache.shape == (m, 96) and positions.shape == (m,)
            and q_norm.weight.shape == k_norm.weight.shape == (128,)
            and all(z.device == q.device and z.dtype == torch.bfloat16 and z.data_ptr() % 8 == 0
                    for z in (q, k, v, q_norm.weight, k_norm.weight, cos_sin_cache))
            and all(z.is_contiguous() for z in (q_norm.weight, k_norm.weight, cos_sin_cache))
            and not torch.cuda.is_current_stream_capturing()):
        return fallback()
    from .minimax_h3_runtime import identity_positions
    if not identity_positions(positions):
        return fallback()
    y = q.new_empty((m, 112, 128))
    with torch.cuda.device(q.device):
        rc = library().launch(q.data_ptr(), q_norm.weight.data_ptr(), k_norm.weight.data_ptr(),
                              cos_sin_cache.data_ptr(), y.data_ptr(),
                              torch.cuda.current_stream(q.device).cuda_stream, m, 1, 256)
    if rc:
        raise RuntimeError(f"H3 QK launch failed: {rc}")
    hit("qk")
    return y.split(56, 1)
