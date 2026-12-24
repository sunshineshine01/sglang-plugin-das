import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3_runtime as rt
from hcu_sglang.multimodal_gen import minimax_h3_spargeattn as sparse
from hcu_sglang.multimodal_gen import minimax_h3_qknorm_rope_gfx938 as qk


class VideoDispatchTests(unittest.TestCase):
    def test_default_off(self):
        with patch.dict("os.environ", {"SGLANG_HCU_H3_VIDEO": ""}):
            self.assertFalse(rt.options())
        def fallback(*args, **kwargs):
            return 42
        x = torch.ones((2, 4))
        self.assertEqual(sparse.around_attention(fallback, None, x, x, x), 42)
        self.assertEqual(qk.around_qk(fallback, x, x, None, None, 128, None, None, None), 42)

    def test_step_cleanup(self):
        token = rt._request.set({"qk"})
        try:
            with self.assertRaises(ValueError), torch.inference_mode(), rt.around_step(
                    lambda *args, **kwargs: nullcontext(), None, 0, batch=None):
                self.assertTrue(rt.active("qk"))
                raise ValueError
            self.assertIsNone(rt._step.get())
        finally:
            rt._request.reset(token)

    def test_shapes(self):
        self.assertEqual(sparse._LENGTHS, {4720:37760, 9184:73436})

    def test_video_options(self):
        with patch.dict("os.environ", {"SGLANG_HCU_H3_VIDEO": "all"}):
            self.assertEqual(rt.options(), {"qk", "sparge"})
        with patch.dict("os.environ", {"SGLANG_HCU_H3_VIDEO": "gemm"}):
            with self.assertRaises(ValueError):
                rt.options()
