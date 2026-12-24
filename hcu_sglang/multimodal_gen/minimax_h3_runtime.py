import json
from pathlib import Path
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from hcu_sglang.utils.detection import get_gcn_arch, is_hcu

_request = ContextVar("h3_video_options", default=frozenset())
_step = ContextVar("h3_video_step", default=None)
_features = frozenset(("qk", "sparge"))
_log = logging.getLogger(__name__)


def options():
    value = os.getenv("SGLANG_HCU_H3_VIDEO", "").strip().lower()
    if value == "all":
        return _features
    selected = frozenset(item.strip() for item in value.split(",") if item.strip())
    if not selected <= _features:
        raise ValueError("SGLANG_HCU_H3_VIDEO expects all or a subset of qk,sparge")
    return selected


def active(feature):
    return _step.get() is not None and feature in _request.get() and not torch.is_grad_enabled() and not torch.compiler.is_compiling()


def hit(name):
    state = _step.get()
    if state is not None:
        state[name] = state.get(name, 0) + 1


def run_video(original, stage, batch, server_args):
    selected = options()
    if not (selected and getattr(server_args, "num_gpus", None) == 8
            and getattr(server_args, "model_variant", None) == "fl2va"
            and not getattr(batch, "enable_teacache", False)
            and is_hcu() and get_gcn_arch().split(":")[0] == "gfx938"):
        return original(stage, batch, server_args)
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_tp_world_size, get_ring_parallel_world_size, get_ulysses_parallel_world_size,
    )
    if (get_tp_world_size(), get_ring_parallel_world_size(), get_ulysses_parallel_world_size()) != (1, 1, 8):
        return original(stage, batch, server_args)
    pos_token = _positions.set(None)
    token = _request.set(selected)
    try:
        return original(stage, batch, server_args)
    finally:
        _positions.reset(pos_token)
        _request.reset(token)


@contextmanager
def around_step(original, stage, step_index, *, batch):
    with original(stage, step_index, batch=batch):
        if not _request.get():
            yield
            return
        counters = {}
        token = _step.set(counters)
        try:
            yield
            directory = os.getenv("SGLANG_HCU_H3_AUDIT_DIR")
            if directory:
                rank = torch.distributed.get_rank()
                with (Path(directory) / f"rank{rank}.jsonl").open("a") as f:
                    f.write(json.dumps(dict(rank=rank, step=step_index, **counters)) + "\n")
            elif os.getenv("SGLANG_HCU_H3_AUDIT") == "1":
                _log.info("H3 video rank=%d index=%d hits=%s", torch.distributed.get_rank(), step_index, counters)
        finally:
            _step.reset(token)


def register_hooks(registry, kind):
    from .minimax_h3_spargeattn import around_attention
    from .minimax_h3_qknorm_rope_gfx938 import around_qk
    root = "sglang.multimodal_gen.runtime."
    registry.register(root + "pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising.MiniMaxH3DenoisingStage._profile_denoising_step", around_step, kind)
    registry.register(root + "models.dits.minimax_h3._minimax_h3_attention_core_impl", around_attention, kind)
    registry.register(root + "models.dits.minimax_h3._apply_qk_norm_rope", around_qk, kind)


_positions = ContextVar("h3_video_positions", default=None)


def identity_positions(pos):
    previous = _positions.get()
    if previous is not None and previous[0] is pos:
        return previous[1]
    ok = torch.equal(pos, torch.arange(pos.numel(), device=pos.device, dtype=pos.dtype))
    _positions.set((pos, ok))
    return ok
