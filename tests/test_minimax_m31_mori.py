# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
import unittest
from collections import namedtuple
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch


class BaseDispatcher:
    def __init__(self):
        self.quant_config = {}


def load_dispatcher():
    recorder = Mock()
    with patch.dict(sys.modules, {
        "sglang.srt.environ": SimpleNamespace(
            envs=SimpleNamespace(SGLANG_MORI_EP_V2=Mock(get=lambda: False))
        ),
        "sglang.srt.eplb.expert_distribution": SimpleNamespace(
            get_global_expert_distribution_recorder=lambda: recorder
        ),
        "sglang.srt.layers.moe.token_dispatcher.base": SimpleNamespace(
            BaseDispatcher=BaseDispatcher
        ),
        "sglang.srt.layers.moe.token_dispatcher.deepep": SimpleNamespace(
            DeepEPLLDispatchOutput=namedtuple("LL", "x scales ids weights counts expected"),
            DeepEPNormalDispatchOutput=namedtuple("Normal", "x scales ids weights sizes"),
        ),
        "sglang.srt.layers.moe.utils": SimpleNamespace(
            get_deepep_mode=Mock(), get_moe_a2a_backend=Mock(),
            is_sbo_enabled=lambda: False, is_tbo_enabled=lambda: False,
        ),
        "sglang.srt.runtime_context": SimpleNamespace(get_parallel=Mock(), get_disagg=Mock()),
    }):
        path = Path(__file__).parents[1] / "hcu_sglang/layers/moe/minimax_m31_mori.py"
        spec = importlib.util.spec_from_file_location("mori_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module, recorder


class TestMoriDispatcher(unittest.TestCase):
    def setUp(self):
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(patch.object(
            sys, "path", [str(Path(__file__).parents[1]), *sys.path]
        ))
        self.patches.enter_context(patch.dict(os.environ, HCU_MORI_SHARED_OAI_INT8="0"))
        os.environ.pop("HCU_MORI_SHARED_OAI_INT8_MIN_ROWS", None)
        from hcu_sglang.layers.moe import minimax_m31_prefill_overlap

        self.overlap = minimax_m31_prefill_overlap
        self.m, self.recorder = load_dispatcher()
        self.m.get_moe_a2a_backend.return_value.is_mori.return_value = True
        self.config = SimpleNamespace(get_name=lambda: "slimquant_w4a8_marlin")
        self.method = type("SlimQuantW4A8Int8MarlinMoEMethod", (), {})()
        self.method.quant_config = self.config
        self.engine = Mock(split=False, normal=False)
        self.runner = SimpleNamespace(num_local_experts=16, runner_backend=object())

    def dispatcher(self):
        with patch.object(self.m, "_engine", return_value=self.engine):
            return self.m._create_dispatcher(Mock(), self.runner, self.method)

    def test_non_mori_calls_current_original(self):
        self.m.get_moe_a2a_backend.return_value.is_mori.return_value = False
        original = Mock()
        self.assertIs(self.m._create_dispatcher(original, self.runner, self.method),
                      original.return_value)
        original.assert_called_once_with(self.runner, quant_method=self.method)

    def test_replicate_only_shared_mlp(self):
        original = Mock()
        for suffix, expected in (("shared_experts", "replicated"), ("dense", "tp")):
            self.m._init_mlp(original, object(), object(), self.config, "moe." + suffix,
                              parallel_group="tp")
            self.assertEqual(original.call_args.kwargs["parallel_group"], expected)

    def test_empty_and_nonempty_must_pair_dispatch_and_combine(self):
        dispatcher = self.dispatcher()
        moe = SimpleNamespace(experts=SimpleNamespace(dispatcher=dispatcher), forward_deepep=Mock())
        for n in (0, 64):
            x = torch.randn(n, 16, dtype=torch.bfloat16)
            self.assertIs(self.m._forward(Mock(), moe, x, None), moe.forward_deepep.return_value)
            topk = SimpleNamespace(
                topk_ids=torch.arange(4, dtype=torch.int32).expand(n, -1),
                topk_weights=torch.full((n, 4), 0.25, dtype=torch.bfloat16),
            )
            counts = torch.arange(16, dtype=torch.int32)
            handle = object()
            self.engine.dispatch.return_value = ((x, "s"), counts, handle)
            result = dispatcher.dispatch(x, topk)
            self.assertEqual(result.ids.dtype, torch.int64)
            self.assertEqual(result.weights.dtype, torch.float32)
            self.assertTrue(result.ids.is_contiguous())
            self.assertEqual(result.expected, n // 4 + 1)
            self.recorder.on_deepep_dispatch_low_latency.assert_called_with(counts)
            with self.assertRaisesRegex(RuntimeError, "previous combine"):
                dispatcher.dispatch(x, topk)
            data = SimpleNamespace(hidden_states=x, topk_ids=result.ids, topk_weights=result.weights)
            dispatcher.combine(data)
            self.engine.combine.assert_called_with(x, result.ids, result.weights, handle, None)
            with self.assertRaisesRegex(RuntimeError, "without a matching"):
                dispatcher.combine(data)

    def test_shared_projection_runs_in_split_windows(self):
        self.engine.split = True
        dispatcher = self.dispatcher()
        calls = []

        class Experts:
            def __call__(self, x, topk):
                calls.append("dispatch")
                dispatcher.after_dispatch_send()
                calls.append("combine")
                dispatcher.after_combine_send()
                return x + topk

        experts = Experts()
        experts.dispatcher = dispatcher
        moe = SimpleNamespace(
            experts=experts, topk=lambda x, scores: scores, _compute_router_logits=lambda x: x * 2,
            shared_experts=SimpleNamespace(
                gate_up_proj=lambda x: (x + 1, calls.append("gate")),
                _swiglu_oai_mxfp8=lambda x: None, act_fn=lambda x: x * 3,
                down_proj=lambda x: (x + 1, calls.append("down")),
            ),
        )
        result = self.m._forward(Mock(), moe, torch.ones(1), None)
        self.assertEqual(result.item(), 10)
        self.assertEqual(calls, ["dispatch", "gate", "combine", "down"])
        self.assertIsNone(dispatcher.after_dispatch_send)
        self.assertIsNone(dispatcher.after_combine_send)

    def normal_dispatcher(self, role, n):
        self.m.get_disagg.return_value.disaggregation_mode = role
        self.engine.normal = True
        self.engine.first_expert = 16
        self.runner.num_local_experts = 2
        x = torch.tensor([[2, 4], [8, 12], [99, 99]], dtype=torch.bfloat16)
        weights = torch.tensor([[0.25, 0.5, 0.25], [0.125, 0.75, 0.125], [1., 2., 3.]])
        ids = torch.tensor([[17, 16, 18], [15, 16, -1], [16, 17, 15]], dtype=torch.int32)
        total = torch.tensor([n], dtype=torch.int32)
        self.engine.dispatch.return_value = (x, weights, None, ids, total, "routing")
        self.patches.enter_context(patch.object(
            self.m, "_quantize",
            side_effect=lambda x: (x.to(torch.int8), torch.ones((x.shape[0], 1))),
        ))
        topk = SimpleNamespace(topk_ids=ids[:0], topk_weights=weights[:0])
        return self.dispatcher(), x[:0], topk

    def test_prefill_masks_stale_rows_and_nonlocal_experts(self):
        for n in (2, 0):
            dispatcher, x, topk = self.normal_dispatcher("prefill", n)
            out = dispatcher.dispatch(x, topk)
            self.assertEqual(out.ids.tolist(), [[1, 0, -1], [-1, 0, -1]][:n])
            self.assertEqual(out.sizes, [256, 256] if n else [0, 0])
            self.assertEqual(out.x.shape, (n, 2))
            weighted = out.x.bfloat16()
            dispatcher.combine((weighted, out.ids, out.weights))
            self.engine.combine.assert_called_with(weighted, "routing")

    def test_fused_prefill_reuses_device_stats_and_preserves_decode(self):
        local = torch.tensor([[1, 0, -1], [-1, 0, -1], [0, 1, 0]], dtype=torch.int64)
        stats = torch.tensor([2, 2, 1], dtype=torch.int32)
        routes = Mock(return_value=(local, stats))
        with (
            patch.dict(os.environ, HCU_MORI_PREFILL_FUSED_ROUTES="1"),
            patch.dict(sys.modules, {
                "hcu_adapter.kernels.mori_routes_triton": SimpleNamespace(prefill_routes=routes),
            }),
            patch.object(self.m, "_local_routes", side_effect=AssertionError),
            patch.object(torch, "cat", side_effect=AssertionError),
        ):
            dispatcher, x, topk = self.normal_dispatcher("prefill", 2)
            out = dispatcher.dispatch(x, topk)
            self.assertEqual(out.sizes, [256, 256])
            self.assertEqual(out.ids.tolist(), [[1, 0, -1], [-1, 0, -1]])
            counts = self.recorder.on_deepep_dispatch_low_latency.call_args.args[0]
            self.assertEqual(counts.tolist(), [2, 1])
            self.assertEqual(counts.data_ptr(), stats[1:].data_ptr())
            self.assertEqual(routes.call_count, 1)
            decode, _, _ = self.normal_dispatcher("decode", 2)
            self.assertIsNone(decode.prefill_routes)
            self.engine.normal = False
            self.assertIsNone(self.dispatcher().prefill_routes)

    def test_normal_decode_masks_padding_and_weights_once(self):
        def scatter(x, scales, ids, sizes, packed, packed_scales, total, counts_are_aligned):
            self.assertTrue(counts_are_aligned)
            self.assertEqual(total, 512)
            self.assertEqual(sizes.tolist(), [256, 256])
            index = torch.full_like(ids, -1, dtype=torch.int32)
            offsets = [0, 256]
            for i, row in enumerate(ids.tolist()):
                for k, expert in enumerate(row):
                    if expert < 0:
                        continue
                    j = offsets[expert]
                    packed[j] = x[i]
                    packed_scales[j] = scales[i]
                    index[i, k] = j
                    offsets[expert] += 1
            return None, index

        def gather(x, ids, weights, index, output):
            output.zero_()
            for i, row in enumerate(ids.tolist()):
                for k, expert in enumerate(row):
                    if expert >= 0:
                        output[i] += x[index[i, k]] * weights[i, k]

        dispatcher, x, topk = self.normal_dispatcher("decode", 2)
        self.patches.enter_context(patch.dict(sys.modules, {
            "hcu_sglang.layers.moe.deepep_fp8": SimpleNamespace(
                _ep_scatter_with_optional_lightop=scatter, _ep_gather_with_optional_lightop=gather,
            )
        }))
        out = dispatcher.dispatch(x, topk)
        self.assertEqual(out.counts.tolist(), [2, 1])
        self.assertEqual(out.ids.tolist()[-1], [-1, -1, -1])
        self.assertEqual(out.x.shape, (2, 256, 2))
        experts = out.x.bfloat16()
        experts[1, 0] *= 2
        dispatcher.combine((experts, out.ids, out.weights))
        result, routing = self.engine.combine.call_args.args
        self.assertEqual(routing, "routing")
        self.assertEqual(result.tolist(), [[2., 4.], [6., 9.], [0., 0.]])

    def test_chunked_prefill_matches_rounds_on_empty_and_uneven_ranks(self):
        for n in (0, 3, 9):
            with self.subTest(rows=n):
                batch = SimpleNamespace()
                x = torch.arange(n * 2).view(n, 2)
                engine = SimpleNamespace(shape=SimpleNamespace(capacity=4))
                forward = Mock(side_effect=lambda chunk, batch: chunk + 2)
                moe = SimpleNamespace(layer_id=4, forward_deepep=forward)
                sizes = [min(4, max(0, n - i)) for i in (0, 4, 8)]
                with patch.object(torch.distributed, "all_reduce",
                                  side_effect=lambda t, **kw: t.fill_(9)) as reduce:
                    for layer in (4, 5):
                        moe.layer_id = layer
                        y = self.m._prefill(moe, engine, x, batch)
                        self.assertTrue(torch.equal(y, x + 2))
                    self.assertEqual(reduce.call_count, 1)
                    self.assertEqual([c.args[0].shape[0] for c in forward.call_args_list], sizes * 2)
                    moe.layer_id = 4
                    self.m._prefill(moe, engine, x, batch)
                    self.assertEqual(reduce.call_count, 2)

    def overlap_fixture(self, capacity=None):
        self.patches.enter_context(patch.dict(os.environ, HCU_MORI_PREFILL_SHARED_OVERLAP="1"))
        if capacity is None:
            os.environ.pop("HCU_MORI_PREFILL_CAPACITY", None)
        else:
            os.environ["HCU_MORI_PREFILL_CAPACITY"] = str(capacity)
            self.engine.shape = SimpleNamespace(capacity=capacity)
            self.engine.prefill_peak = -1
        dispatcher, _, _ = self.normal_dispatcher("prefill", 0)
        events = []
        main, side = Mock(name="main"), Mock(name="side")
        main.wait_stream.side_effect = lambda stream: events.append(("join", stream))
        side.wait_stream.side_effect = lambda stream: events.append(("wait", stream))
        stream_for = Mock(return_value=side)
        forward = SimpleNamespace(sp_active=False)
        guard = SimpleNamespace(symmetric=False, capture=False, breakable=False)
        self.patches.enter_context(patch.dict(sys.modules, {
            "sglang.srt.runtime_context": SimpleNamespace(
                get_stream=stream_for, get_forward=lambda: forward,
            ),
            "sglang.srt.model_executor.forward_batch_info": SimpleNamespace(
                ForwardMode=SimpleNamespace(EXTEND="extend", SPLIT_PREFILL="split"),
            ),
            "sglang.srt.model_executor.runner": SimpleNamespace(
                get_is_capture_mode=lambda: guard.capture,
            ),
            "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph": SimpleNamespace(
                is_in_breakable_cuda_graph=lambda: guard.breakable,
            ),
            "sglang.srt.distributed.device_communicators.pynccl_allocator": SimpleNamespace(
                is_symmetric_memory_enabled=lambda: guard.symmetric,
            ),
        }))

        @contextmanager
        def use_stream(stream):
            self.assertIs(stream, side)
            events.append("enter")
            try:
                yield
            finally:
                events.append("leave")

        self.patches.enter_context(patch.object(torch.version, "hip", "test"))
        self.patches.enter_context(patch.object(torch.Tensor, "is_cuda", True))
        self.patches.enter_context(patch.object(torch.Tensor, "record_stream",
            lambda x, stream: events.append(("record", stream, len(x)))))
        self.patches.enter_context(patch.object(torch.cuda, "current_stream", return_value=main))
        self.patches.enter_context(patch.object(torch.cuda, "stream", side_effect=use_stream))
        self.patches.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=False))
        gate = SimpleNamespace(parallel_group="replicated", tp_group=None, gather_output=False)
        down = SimpleNamespace(
            parallel_group="replicated", tp_group=None, input_is_parallel=True,
            reduce_results=False, use_dp_attention_reduce=False, use_decode_attn_tp=False,
        )
        moe = SimpleNamespace(
            layer_id=4, num_fused_shared_experts=0, tp_size=8,
            shared_experts=SimpleNamespace(gate_up_proj=gate, down_proj=down),
            experts=SimpleNamespace(dispatcher=dispatcher, _minimax_w4a8_hipc=True),
            _forward_shared_experts=Mock(side_effect=lambda x: events.append("shared") or x * 2),
            _forward_router_experts=Mock(side_effect=lambda x: events.append("router") or x + 1),
            forward_deepep=Mock(side_effect=lambda x, batch: events.append(("base", len(x))) or x * 3 + 1),
        )
        return SimpleNamespace(
            moe=moe, events=events, main=main, side=side, stream_for=stream_for,
            flags=forward, guard=guard, batch=SimpleNamespace(forward_mode="extend"),
        )

    def lightop_fixture(self, *, decode=False):
        os.environ["HCU_MORI_SHARED_OAI_INT8"] = "1"
        f = self.overlap_fixture()
        if decode:
            self.m.get_disagg.return_value.disaggregation_mode = "decode"
            self.engine.normal, self.engine.split = False, True
            dispatcher = self.dispatcher()

            class Experts:
                _minimax_w4a8_hipc = True

                def __call__(self, x, topk):
                    f.events.append("dispatch")
                    dispatcher.after_dispatch_send()
                    f.events.append("combine")
                    dispatcher.after_combine_send()
                    return x + 1

            f.moe.experts = Experts()
            f.moe.experts.dispatcher = dispatcher
            f.moe._compute_router_logits = lambda x: x
            f.moe.topk = lambda x, scores: scores
            f.batch.forward_mode = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True)
        context = sys.modules["sglang.srt.runtime_context"]
        context.get_parallel = lambda: SimpleNamespace(tp_group=object())
        allocator = sys.modules["sglang.srt.distributed.device_communicators.pynccl_allocator"]
        allocator.use_symmetric_memory = lambda group, disabled: nullcontext()
        self.patches.enter_context(patch.dict(sys.modules, {
            "sglang.srt.layers.dp_attention": SimpleNamespace(is_allocation_symmetric=lambda: False),
        }))
        shared = f.moe.shared_experts
        shared.fuse_swiglu_oai_mxfp8 = True
        shared.swiglu_alpha, shared.swiglu_limit = 1.702, 7.0
        shared.gate_up_proj = Mock(parallel_group="replicated", tp_group=None, gather_output=False)
        shared.gate_up_proj.side_effect = lambda x: (x, f.events.append("gate"))
        shared._swiglu_oai_mxfp8 = lambda x: None
        shared.act_fn = lambda x: x[:, :3072]
        down = Mock(**vars(shared.down_proj))
        shared.down_proj = down
        down.bias, down.input_size_per_partition = None, 3072
        down.side_effect = lambda x: (torch.cat((x, x), dim=1) * 2, f.events.append("original"))
        down.quant_method = type("SlimQuantW4A8Int8LinearMethod", (), {})()
        down.quant_method.supports_prequantized_input = True

        def quantize(x, alpha, beta, limit):
            self.assertEqual((alpha, beta, limit), (1.702, 1.0, 7.0))
            f.events.append("lightop")
            f.q = x[:, :3072].contiguous().to(torch.int8)
            f.scales = torch.full((len(x), 1), 2.0)
            return f.q, f.scales

        def apply(layer, x, bias, input_quant_args):
            self.assertIs(layer, down)
            self.assertIsNone(bias)
            self.assertIs(input_quant_args[0], f.q)
            self.assertIs(input_quant_args[1], f.scales)
            self.assertEqual(x.shape, f.q.shape)
            f.events.append("down")
            return torch.cat((f.q, f.q), dim=1).to(x.dtype) * f.scales.to(x.dtype)

        down.quant_method.apply = Mock(side_effect=apply)
        f.quantize = Mock(side_effect=quantize)
        f.resolve = self.patches.enter_context(patch.object(
            self.overlap, "_lightop_swiglu_int8", return_value=f.quantize,
        ))
        f.down = down
        f.x = torch.ones((16, 6144), dtype=torch.bfloat16)
        return f

    def test_lightop_prefill_consumes_quantized_input_once_on_side_stream(self):
        f = self.lightop_fixture()
        out = self.m._forward(Mock(), f.moe, f.x, f.batch)
        self.assertTrue(torch.equal(out, f.x * 4))
        self.assertEqual([e for e in f.events if isinstance(e, str)],
                         ["enter", "gate", "lightop", "down", "leave", "router"])
        f.down.assert_not_called()
        f.down.quant_method.apply.assert_called_once()
        f.moe._forward_shared_experts.assert_not_called()
        self.assertEqual(f.events[-2:], [("join", f.side), ("record", f.main, len(f.x))])

    def test_lightop_split_verify_preserves_windows_and_cleans_up_on_error(self):
        f = self.lightop_fixture(decode=True)
        dispatcher = f.moe.experts.dispatcher
        out = self.m._forward(Mock(), f.moe, f.x, f.batch)
        self.assertTrue(torch.equal(out, f.x * 4))
        self.assertEqual(f.events, ["dispatch", "gate", "combine", "lightop", "down"])
        f.down.assert_not_called()
        f.batch.forward_mode.is_decode = lambda: True
        f.quantize.side_effect = RuntimeError("native failure")
        with self.assertRaisesRegex(RuntimeError, "native failure"):
            self.m._forward(Mock(), f.moe, f.x, f.batch)
        self.assertIsNone(dispatcher.after_dispatch_send)
        self.assertIsNone(dispatcher.after_combine_send)
        f.down.assert_not_called()

    def test_lightop_prefill_fallback_and_failure_do_not_repeat_projections(self):
        f = self.lightop_fixture()
        f.resolve.return_value = None
        self.m._forward(Mock(), f.moe, f.x, f.batch)
        f.moe._forward_shared_experts.assert_called_once()
        f.moe.shared_experts.gate_up_proj.assert_not_called()
        f.resolve.return_value = f.quantize
        for obj, name, value in (
            (f.down, "input_size_per_partition", 4096), (f.down, "bias", object()),
            (f.down.quant_method, "supports_prequantized_input", False),
            (f.moe.shared_experts, "fuse_swiglu_oai_mxfp8", False),
        ):
            with self.subTest(name=name), patch.object(obj, name, value):
                self.m._forward(Mock(), f.moe, f.x, f.batch)
                f.quantize.assert_not_called()
        self.m._forward(Mock(), f.moe, f.x.float(), f.batch)
        f.quantize.assert_not_called()
        f.quantize.side_effect = RuntimeError("native failure")
        with self.assertRaisesRegex(RuntimeError, "native failure"):
            self.m._forward(Mock(), f.moe, f.x, f.batch)
        self.assertEqual(f.events[-1], ("join", f.side))
        f.down.quant_method.apply.assert_not_called()

    def test_lightop_split_skips_sequence_parallel_and_non_verify_extend(self):
        f = self.lightop_fixture(decode=True)
        f.flags.sp_active = True
        self.m._forward(Mock(), f.moe, f.x, f.batch)
        f.flags.sp_active = False
        f.batch.forward_mode.is_target_verify = lambda: False
        self.m._forward(Mock(), f.moe, f.x, f.batch)
        f.quantize.assert_not_called()
        self.assertEqual(f.down.call_count, 2)

    def test_lightop_role_and_switch_isolation(self):
        self.assertFalse(self.overlap_fixture().moe.experts.dispatcher.shared_oai_int8)
        os.environ["HCU_MORI_SHARED_OAI_INT8"] = "1"
        os.environ["HCU_MORI_PREFILL_SHARED_OVERLAP"] = "0"
        self.assertFalse(self.normal_dispatcher("prefill", 0)[0].shared_oai_int8)
        self.assertFalse(self.normal_dispatcher("decode", 0)[0].shared_oai_int8)
        self.engine.normal = False
        self.assertFalse(self.dispatcher().shared_oai_int8)
        self.engine.split = True
        self.assertTrue(self.dispatcher().shared_oai_int8)
        self.m.get_disagg.return_value.disaggregation_mode = "prefill"
        self.assertFalse(self.dispatcher().shared_oai_int8)

    def test_lightop_verify_noncontiguous_intermediate_keeps_standard_down(self):
        f = self.lightop_fixture(decode=True)
        gate = f.moe.shared_experts.gate_up_proj
        gate.side_effect = lambda x: (torch.ones((6144, len(x)), dtype=x.dtype).t(), None)
        out = self.m._forward(Mock(), f.moe, f.x, f.batch)
        self.assertTrue(torch.equal(out, f.x * 4))
        f.quantize.assert_not_called()
        f.down.assert_called_once()
        gate.assert_called_once()

    def test_lightop_min_rows_applies_per_slice_and_is_read_once(self):
        f = self.lightop_fixture()
        os.environ["HCU_MORI_SHARED_OAI_INT8_MIN_ROWS"] = "1"
        for n in (1, 8, 15, 16):
            self.m._forward(Mock(), f.moe, f.x[:n], f.batch)
        self.assertEqual(f.moe._forward_shared_experts.call_count, 3)
        f.quantize.assert_called_once()
        f.moe.experts.dispatcher = self.dispatcher()
        self.m._forward(Mock(), f.moe, f.x[:8], f.batch)
        self.assertEqual(f.quantize.call_count, 2)
        for value in ("0", "-1", "1.5"):
            with self.subTest(value=value), patch.dict(os.environ, HCU_MORI_SHARED_OAI_INT8_MIN_ROWS=value):
                with self.assertRaisesRegex(ValueError, "HCU_MORI_SHARED_OAI_INT8_MIN_ROWS"):
                    self.dispatcher()

    def test_overlap_is_opt_in_and_prefill_normal_only(self):
        with patch.dict(os.environ):
            os.environ.pop("HCU_MORI_PREFILL_SHARED_OVERLAP", None)
            self.assertFalse(self.normal_dispatcher("prefill", 0)[0].prefill_shared_overlap)
            os.environ["HCU_MORI_PREFILL_SHARED_OVERLAP"] = "1"
            self.assertTrue(self.normal_dispatcher("prefill", 0)[0].prefill_shared_overlap)
            self.assertFalse(self.normal_dispatcher("decode", 0)[0].prefill_shared_overlap)
            self.engine.normal = False
            self.m.get_disagg.return_value.disaggregation_mode = "prefill"
            self.assertFalse(self.dispatcher().prefill_shared_overlap)

    def test_overlap_without_split_prefill_mode(self):
        f = self.overlap_fixture()
        x = torch.ones(2, 2)
        modes = sys.modules["sglang.srt.model_executor.forward_batch_info"]
        with patch.object(modes, "ForwardMode", SimpleNamespace(EXTEND="extend")):
            result = self.m._forward(Mock(), f.moe, x, f.batch)
            self.assertTrue(torch.equal(result, x * 3 + 1))
            f.stream_for.assert_called_once()
            f.batch.forward_mode = "verify"
            self.m._forward(Mock(), f.moe, x, f.batch)
            f.moe.forward_deepep.assert_called_once_with(x, f.batch)
            f.stream_for.assert_called_once()

    def test_overlap_joins_and_tracks_storage_per_nonempty_slice(self):
        f = self.overlap_fixture(capacity=4)
        x = torch.arange(10).reshape(5, 2)
        f.batch.forward_mode = "split"
        with patch.object(torch.distributed, "all_reduce", side_effect=lambda t, **kw: t.fill_(9)):
            result = self.m._forward(Mock(), f.moe, x, f.batch)
        self.assertTrue(torch.equal(result, x * 3 + 1))
        expected = []
        for n in (4, 1):
            expected += [
                ("wait", f.main), ("record", f.side, n), "enter", "shared", "leave",
                "router", ("join", f.side), ("record", f.main, n),
            ]
        self.assertEqual(f.events, expected + [("base", 0)])
        self.assertEqual(f.stream_for.call_count, 1)

    def test_overlap_falls_back_before_using_a_stream(self):
        f = self.overlap_fixture()
        gate, down = f.moe.shared_experts.gate_up_proj, f.moe.shared_experts.down_proj
        x = torch.ones(2, 2)
        for obj, name, value in (
            (f.batch, "forward_mode", "verify"), (f.moe, "shared_experts", None),
            (f.moe, "num_fused_shared_experts", 1), (f.moe.experts, "_minimax_w4a8_hipc", False),
            (gate, "parallel_group", "tp"), (gate, "tp_group", object()),
            (down, "parallel_group", "tp"), (down, "reduce_results", True),
            (down, "use_decode_attn_tp", True), (down, "use_dp_attention_reduce", True),
            (f.flags, "sp_active", True), (f.guard, "symmetric", True),
            (f.guard, "capture", True), (f.guard, "breakable", True),
            (self.m, "is_sbo_enabled", lambda: True), (self.m, "is_tbo_enabled", lambda: True),
            (torch.cuda, "is_current_stream_capturing", lambda: True),
            (torch.Tensor, "is_cuda", False), (torch.version, "hip", None),
        ):
            with self.subTest(name=name), patch.object(obj, name, value):
                self.m._forward(Mock(), f.moe, x, f.batch)
                self.assertEqual(f.events.pop(), ("base", 2))
        self.m._forward(Mock(), f.moe, x[:0], f.batch)
        self.assertEqual(f.events, [("base", 0)])
        f.stream_for.assert_not_called()
        f.stream_for.return_value = f.main
        self.m._forward(Mock(), f.moe, x, f.batch)
        self.assertEqual(f.events[-1], ("base", 2))

    def test_overlap_joins_on_failure_and_can_reuse_both_streams(self):
        f = self.overlap_fixture()
        x = torch.arange(6).reshape(3, 2)
        for name in ("_forward_shared_experts", "_forward_router_experts"):
            with self.subTest(name=name), patch.object(f.moe, name, side_effect=ValueError(name)):
                with self.assertRaisesRegex(ValueError, name):
                    self.m._forward(Mock(), f.moe, x, f.batch)
                self.assertEqual(f.events[-1], ("join", f.side))
        result = self.m._forward(Mock(), f.moe, x, f.batch)
        self.assertTrue(torch.equal(result, x * 3 + 1))
        self.assertEqual(f.main.wait_stream.call_count, 3)
        self.assertEqual(f.side.wait_stream.call_count, 3)


if __name__ == "__main__":
    unittest.main()
