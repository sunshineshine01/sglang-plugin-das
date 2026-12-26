from __future__ import annotations

import ast
from enum import Enum
import functools
import os
from pathlib import Path
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock

import torch


ROOT = Path(__file__).resolve().parents[2]
QUANT_SOURCE = Path(os.environ.get(
    "HCU_DSPARK_CT_SOURCE",
    ROOT / "hcu_sglang/layers/quantization/slimquant_w4a8_marlin.py",
))


def selected_class(path, name, names, namespace, base=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if getattr(node, "name", None) == name)
    cls.body = [node for node in cls.body if getattr(node, "name", None) in names]
    if len(cls.body) != len(names):
        raise AssertionError((name, names))
    cls.bases = [] if base is None else [ast.Name(id="FixtureBase", ctx=ast.Load())]
    namespace["FixtureBase"] = base
    if name == "HCUW4A8Int8DeepEPMoEMethod":
        helpers = [node for node in tree.body if getattr(node, "name", None)
                   in {"_DeferredW4A8Transpose", "_load_local_w4a8"}]
        exec(compile(ast.Module(body=helpers, type_ignores=[]), str(path), "exec"), namespace)
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


class Location:
    num_logical_experts = 128

    def __init__(self):
        self.calls = []

    def logical_to_all_physical(self, layer_id, expert_id, require_global_experts):
        self.calls.append((layer_id, expert_id, require_global_experts))
        return [{7: 88, 88: 7, 11: 35, 35: 11}.get(expert_id, expert_id)]


def fixture(*, rank=0, stage=0, tp_rank=0, tp_size=1, metadata=True,
            draft=True, global_experts=False, shared=0, native_loader=False):
    location = Location() if metadata else None
    namespace = dict(torch=torch, Enum=Enum,
        get_global_expert_location_metadata=lambda: location,
        uses_per_rank_fused_shared_slots=lambda: False,
        _maybe_copy_weight_view_before_h2d=lambda value: value,
        _is_hip=False, _is_cpu=False)
    for name in ("KTEPWrapperMethod", "UnquantizedFusedMoEMethod", "Fp8MoEMethod",
                 "ModelOptNvFp4FusedMoEMethod", "CompressedTensorsMxInt4MoE"):
        namespace[name] = type(name, (), {})
    official = Path(os.environ["SGLANG_OFFICIAL_ROOT"])
    path = official / "python/sglang/srt/layers/moe/fused_moe_triton/layer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    enum = next(n for n in tree.body if getattr(n, "name", None) == "FusedMoeWeightScaleSupported")
    exec(compile(ast.Module(body=[enum], type_ignores=[]), str(path), "exec"), namespace)
    new_router = any(getattr(n, "name", None) == "_weight_layout_method" for n in tree.body)
    routing = {"_weight_loader_physical"}
    if new_router:
        routing = {"_weight_loader_expert_ids", "_local_routed_expert_ids"}
        layout = next(n for n in tree.body if getattr(n, "name", None) == "_weight_layout_method")
        exec(compile(ast.Module(body=[layout], type_ignores=[]), str(path), "exec"), namespace)
    native = selected_class(path, "FusedMoE", routing | {
        "weight_loader", "_weight_loader_impl",
        "_map_global_expert_id_to_local_expert_id", "_load_gguf_weight",
        "_load_model_weight_or_group_weight_scale", "_load_per_channel_weight_scale",
        "_load_w13", "_load_w2", "_load_single_value",
    }, namespace)
    quant = selected_class(QUANT_SOURCE, "HCUW4A8Int8DeepEPMoEMethod", {
        "_load_compressed_weight", "create_weights",
    }, dict(torch=torch, functools=functools,
            set_weight_attrs=lambda p, attrs: p.__dict__.update(attrs)))()
    layer = torch.nn.Module()
    for name in vars(native):
        if callable(getattr(native, name)):
            setattr(layer, name, getattr(native, name).__get__(layer))
    if new_router:
        layer.uses_expert_location = not draft
        layer._maybe_load_bf16_shared_expert_as_fp4 = Mock(return_value=False)
    layer._expert_storage_rank = rank
    layer._num_local_routed = 16
    layer._num_global_routed = 128
    layer._has_fused_shared = shared > 0
    layer.num_fused_shared_experts = shared
    layer.num_local_experts = 16 + shared
    layer.moe_ep_size = 8
    layer.layer_id = stage
    layer.moe_tp_rank = tp_rank
    layer.moe_tp_size = tp_size
    layer.quant_method = quant
    layer.scheme = None
    layer.quant_config = S(get_name=lambda: "compressed-tensors")
    layer.moe_runner_config = S(is_gated=True)
    layer.use_triton_kernels = False
    layer.use_flashinfer_trtllm_moe = False
    layer.use_padded_loading = False
    layer.use_presharded_weights = False
    layer._maybe_load_fp8_shared_expert_as_fp4 = Mock(return_value=False)
    original = Mock(wraps=layer.weight_loader)
    quant.create_weights(layer, 128 + shared if global_experts else 16 + shared,
                         16, 16 // tp_size, torch.bfloat16, weight_loader=layer.weight_loader if native_loader else original)
    if draft is not None:
        layer._skip_expert_location = draft
    if global_experts:
        for param in layer.parameters():
            param._sglang_require_global_experts = True
    for param in layer.parameters():
        param.data.fill_(-1)
    return S(layer=layer, location=location, original=original)


def checkpoint(expert, role, suffix):
    offset = expert * 1000 + {"w1": 0, "w3": 100, "w2": 200}[role]
    if suffix == "weight_scale":
        return ((torch.arange(16).float() + offset) / 1024).bfloat16().view(16, 1)
    return torch.arange(32, dtype=torch.int32).reshape(16, 2) + offset


def load_expert(f, expert, *, positional=False):
    for role in ("w1", "w3", "w2"):
        prefix = "w2" if role == "w2" else "w13"
        for suffix in ("weight_packed", "weight_scale"):
            param = getattr(f.layer, prefix + "_" + suffix)
            value = checkpoint(expert, role, suffix)
            if positional:
                param.weight_loader(param, value, prefix + "_" + suffix, role, expert)
            else:
                param.weight_loader(param, value, prefix + "_" + suffix,
                                    shard_id=role, expert_id=expert)


@unittest.skipUnless(os.environ.get("SGLANG_OFFICIAL_ROOT"), "requires official SGLang source")
class ExpertLoadingTests(unittest.TestCase):
    def assert_expert(self, f, expert, local):
        for role in ("w1", "w3", "w2"):
            for suffix in ("weight_packed", "weight_scale"):
                prefix = "w2" if role == "w2" else "w13"
                actual = getattr(f.layer, prefix + "_" + suffix)[local]
                expected = checkpoint(expert, role, suffix).t().contiguous()
                if role in ("w1", "w3"):
                    width = 16 // f.layer.moe_tp_size
                    actual = actual[:, :width] if role == "w1" else actual[:, width:]
                    expected = expected[:, width * f.layer.moe_tp_rank:
                                        width * (f.layer.moe_tp_rank + 1)]
                elif suffix == "weight_packed":
                    width = 2 // f.layer.moe_tp_size
                    expected = expected[width * f.layer.moe_tp_rank:
                                        width * (f.layer.moe_tp_rank + 1)]
                self.assertTrue(torch.equal(actual, expected), (expert, local, role, suffix))

    def test_defer_until_first_local_replica(self):
        for draft in (False, True):
            with self.subTest(draft=draft):
                f = fixture(draft=draft, native_loader=True)
                mapping = {0: [32], 1: [18, 3, 9]}
                f.location.logical_to_all_physical = lambda _, i, __: mapping[i]
                p = f.layer.w2_weight_packed
                value = checkpoint(1, "w2", "weight_packed")
                source = Mock(wraps=value)
                remote_id, local_id = (32, 3) if draft else (0, 1)
                p.weight_loader(p, source, "w2_weight_packed", shard_id="w2", expert_id=remote_id)
                source.t.assert_not_called()
                p.weight_loader(p, source, "w2_weight_packed", shard_id="w2", expert_id=local_id)
                source.t.assert_called_once_with()
                self.assertTrue(torch.equal(p[3], value.t()))
                if draft:
                    self.assertTrue(torch.all(p[9] == -1))
                else:
                    self.assertTrue(torch.equal(p[9], value.t()))

    def test_draft_all_ep_ranks_and_stages_keep_logical_ids(self):
        for stage in (0, 2):
            for rank in range(8):
                with self.subTest(stage=stage, rank=rank):
                    f = fixture(rank=rank, stage=stage)
                    for expert in range(128):
                        load_expert(f, expert)
                    for expert in range(rank * 16, (rank + 1) * 16):
                        self.assert_expert(f, expert, expert % 16)
                    self.assertEqual(f.location.calls, [])

    def test_draft_tp_slices_weights_and_scales(self):
        for tp_rank in (0, 1):
            f = fixture(tp_rank=tp_rank, tp_size=2)
            load_expert(f, 7, positional=True)
            self.assert_expert(f, 7, 7)

    def test_target_preserves_effective_loader_and_remapping(self):
        for draft in (False, None):
            f = fixture(draft=draft)
            load_expert(f, 88)
            self.assert_expert(f, 88, 7)
            self.assertEqual(f.original.call_count, 6)
            self.assertEqual(len(f.location.calls), 6)

    def test_draft_then_target_does_not_change_global_metadata(self):
        f = fixture()
        load_expert(f, 7)
        self.assert_expert(f, 7, 7)
        f.layer._skip_expert_location = False
        f.layer.uses_expert_location = True
        load_expert(f, 88)
        self.assert_expert(f, 88, 7)
        self.assertEqual(len(f.location.calls), 6)

    def test_nonlocal_draft_and_empty_load_preserve_storage(self):
        f = fixture(rank=5)
        load_expert(f, 7)
        self.assertTrue(all(torch.all(p == -1) for p in f.layer.parameters()))
        self.assertEqual(f.location.calls, [])
        self.assertEqual(f.original.call_count, 0)

    def test_absent_metadata_has_same_result(self):
        for draft in (False, True):
            f = fixture(rank=5, metadata=False, draft=draft)
            load_expert(f, 87)
            self.assert_expert(f, 87, 7)

    def test_global_parameter_keeps_global_id(self):
        f = fixture(global_experts=True)
        load_expert(f, 88)
        self.assert_expert(f, 88, 88)
        self.assertTrue(torch.all(f.layer.w13_weight_packed[7] == -1))

    def test_fused_shared_slot_still_uses_native_physical_loader(self):
        f = fixture(rank=5, shared=1)
        load_expert(f, 128)
        self.assert_expert(f, 128, 16)

    def test_real_draft_stage_sets_marker_after_parameter_creation(self):
        f = fixture(draft=None)

        class DecoderFixture:
            def __init__(self, **kwargs):
                self.mlp = S(experts=f.layer)

        stage_type = selected_class(ROOT / "hcu_sglang/speculative_dspark_worker.py",
            "DSparkV4StageMixin", {"__init__"},
            dict(_dspark_stage_config=lambda config: config), base=DecoderFixture)
        stage = stage_type(S(hidden_size=16, hc_pre_from_prev_sublayer=True),
                           layer_id=0, stage_id=1, num_stages=3, num_target_layers=3)
        self.assertIs(stage.mlp.experts, f.layer)
        self.assertTrue(f.layer._skip_expert_location)
        load_expert(f, 7)
        self.assert_expert(f, 7, 7)


if __name__ == "__main__":
    unittest.main()
