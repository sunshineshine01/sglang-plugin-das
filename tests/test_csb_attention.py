# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import io
import json
import os
import subprocess
import sys
import tokenize
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from hcu_sglang.layers.attention import csb
from hcu_sglang.layers.attention.csb import (
    CSBConfig,
    is_bw1000_gfx936_arch,
    is_bw1101_gfx938_arch,
    is_csb_enabled,
)

ROOT = Path(__file__).resolve().parents[1]
CSB_DIR = ROOT / "hcu_sglang/layers/attention/csb"
SEMBLO_DIR = CSB_DIR / "_semblo"


class CSBAttentionTests(unittest.TestCase):
    def test_cold_import_does_not_load_gpu_or_runtime_packages(self):
        code = (
            "import json, sys\n"
            "import hcu_sglang\n"
            "import hcu_sglang.layers.attention.csb as csb\n"
            "forbidden = ('torch', 'triton', 'sglang', 'aiter', 'sglang_hcu_plugin')\n"
            "loaded = [n for n in sys.modules if n.split('.')[0] in forbidden]\n"
            "print(json.dumps({'loaded': loaded, 'enabled': csb.is_csb_enabled()}))\n"
        )
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("HCU_CSB_ENABLE", "CSB_ENABLED")
        }
        env["PYTHONPATH"] = str(ROOT)
        report = json.loads(
            subprocess.check_output(
                [sys.executable, "-S", "-c", code],
                cwd=ROOT,
                text=True,
                env=env,
            )
        )
        self.assertEqual(report["loaded"], [])
        self.assertFalse(report["enabled"])

    def test_config_defaults_and_opt_in_aliases(self):
        cfg = CSBConfig.from_env({})
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.mode, "prefill_hybrid")
        self.assertEqual(cfg.min_prefill_len, 49152)
        self.assertEqual(cfg.engage_above_tokens, 49152)
        self.assertEqual(cfg.topk_divisor, 16)
        self.assertEqual(cfg.budget_divisor, 16)
        self.assertEqual(cfg.block_size, 64)
        self.assertEqual(cfg.page_size, 64)
        self.assertEqual(cfg.kv_dtype, "fp8_e5m2")
        self.assertEqual(cfg.use_fp8_prefill, "auto")
        self.assertEqual(cfg.prefill_chunk_size, 8192)
        self.assertEqual(cfg.q_chunk, 8192)
        self.assertEqual(cfg.routing_keys, "pre")

        self.assertFalse(is_csb_enabled({}))
        self.assertFalse(is_csb_enabled({"HCU_CSB_ENABLE": "0", "CSB_ENABLED": "1"}))
        self.assertTrue(is_csb_enabled({"HCU_CSB_ENABLE": "1"}))
        self.assertTrue(is_csb_enabled({"CSB_ENABLED": "true"}))
        self.assertFalse(is_csb_enabled({"CSB_ENABLED": "off"}))

    def test_config_overrides_and_helpers(self):
        env = {
            "HCU_CSB_ENABLE": "1",
            "CSB_MODE": "full_graph",
            "CSB_MIN_PREFILL_LEN": "65536",
            "CSB_TOPK_DIVISOR": "32",
            "CSB_BLOCK_SIZE": "128",
            "CSB_KV_DTYPE": "bf16",
            "CSB_USE_FP8_PREFILL": "1",
            "CSB_PREFILL_CHUNK_SIZE": "4096",
            "CSB_ROUTING_KEYS": "post",
        }
        cfg = CSBConfig.from_env(env)
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.mode, "full_graph")
        self.assertEqual(cfg.min_prefill_len, 65536)
        self.assertEqual(cfg.topk_divisor, 32)
        self.assertEqual(cfg.block_size, 128)
        self.assertEqual(cfg.kv_dtype, "bf16")
        self.assertEqual(cfg.use_fp8_prefill, "1")
        self.assertEqual(cfg.prefill_chunk_size, 4096)
        self.assertEqual(cfg.routing_keys, "post")

        self.assertEqual(cfg.target_tokens_for(131072), 4096)
        self.assertEqual(cfg.target_tokens_for(1024), 256)
        self.assertEqual(cfg.target_tokens_for(128), 128)
        self.assertEqual(cfg.effective_graph_max_tokens(2) % 256, 0)
        self.assertGreater(
            cfg.effective_graph_max_tokens(1),
            cfg.effective_graph_max_tokens(2),
        )
        self.assertIn("K=L/32", cfg.summary())

        legacy_cfg = CSBConfig.from_env(
            {
                "CSB_ENABLED": "1",
                "CSB_ENGAGE_ABOVE_TOKENS": "73728",
                "CSB_BUDGET_DIVISOR": "8",
                "CSB_PAGE_SIZE": "64",
                "CSB_Q_CHUNK": "16384",
                "CSB_PREFILL_FP8": "0",
            }
        )
        self.assertTrue(legacy_cfg.enabled)
        self.assertEqual(legacy_cfg.min_prefill_len, 73728)
        self.assertEqual(legacy_cfg.topk_divisor, 8)
        self.assertEqual(legacy_cfg.prefill_chunk_size, 16384)
        self.assertEqual(legacy_cfg.use_fp8_prefill, "0")

    def test_config_rejects_invalid_values(self):
        invalid_cases = [
            {"HCU_CSB_ENABLE": "maybe"},
            {"CSB_MODE": "invalid"},
            {"CSB_MIN_PREFILL_LEN": "0"},
            {"CSB_MIN_PREFILL_LEN": "abc"},
            {"CSB_NUM_CLUSTERS": "48"},
            {"CSB_TOPK_DIVISOR": "0"},
            {"CSB_BLOCK_SIZE": "32"},
            {"CSB_KV_DTYPE": "int4"},
            {"CSB_USE_FP8_PREFILL": "sometimes"},
            {"CSB_PREFILL_CHUNK_SIZE": "32"},
            {"CSB_ROUTING_KEYS": "mid"},
            {"CSB_TEMPERATURE": "0"},
            {"CSB_TEMPERATURE": "nan"},
            {"CSB_TEMPERATURE": "inf"},
            {"CSB_TEMPERATURE": "-inf"},
            {"CSB_BETA": "-0.1"},
            {"CSB_BETA": "nan"},
            {"CSB_BETA": "inf"},
            {"CSB_SINK_TOKENS": "-1"},
            {"CSB_DECODE_BLOCK_N": "24"},
            {"CSB_TARGET_TOKENS": "0"},
        ]
        for env in invalid_cases:
            with self.subTest(env=env):
                with self.assertRaises(ValueError):
                    CSBConfig.from_env(env)

    def test_register_hooks_noop_when_disabled_and_idempotent_when_enabled(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(csb.register_hooks())

        registered = []

        class _HookType:
            AFTER = "AFTER"

        class _HookRegistry:
            @classmethod
            def register(cls, target, hook, hook_type):
                registered.append((target, hook.__name__, hook_type))

        fake_registry_mod = types.ModuleType("sglang.srt.plugins.hook_registry")
        fake_registry_mod.HookRegistry = _HookRegistry
        fake_registry_mod.HookType = _HookType

        fake_modules = {
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.plugins": types.ModuleType("sglang.srt.plugins"),
            "sglang.srt.plugins.hook_registry": fake_registry_mod,
        }

        from hcu_sglang.layers.attention.csb import qwen3_5

        saved_flag = qwen3_5._REGISTERED
        qwen3_5._REGISTERED = False
        try:
            with (
                patch.dict(sys.modules, fake_modules),
                patch.dict(
                    os.environ,
                    {"HCU_CSB_ENABLE": "1"},
                    clear=True,
                ),
            ):
                self.assertTrue(csb.register_hooks())
                self.assertTrue(csb.register_hooks())
        finally:
            qwen3_5._REGISTERED = saved_flag

        self.assertEqual(len(registered), 4)
        self.assertEqual(
            [target for target, _, _ in registered],
            list(qwen3_5._QWEN3_5_MODEL_TARGETS),
        )
        self.assertTrue(all(kind == "AFTER" for _, _, kind in registered))

    def test_hardware_gating_separates_bw1000_and_bw1101(self):
        self.assertTrue(is_bw1000_gfx936_arch("gfx936"))
        self.assertTrue(is_bw1000_gfx936_arch("gfx936:sramecc+:xnack-"))
        self.assertFalse(is_bw1000_gfx936_arch("gfx938"))
        self.assertFalse(is_bw1000_gfx936_arch("gfx938:sramecc+:xnack-"))
        self.assertFalse(is_bw1000_gfx936_arch(""))
        self.assertFalse(is_bw1000_gfx936_arch(None))

        self.assertTrue(is_bw1101_gfx938_arch("gfx938"))
        self.assertTrue(is_bw1101_gfx938_arch("gfx938:sramecc+:xnack-"))
        self.assertFalse(is_bw1101_gfx938_arch("gfx936"))
        self.assertFalse(is_bw1101_gfx938_arch(None))

    def test_csb_and_vendored_semblo_ast_import_and_header_hygiene(self):
        py_files = sorted(CSB_DIR.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)

        vendored_modules = {p.stem for p in SEMBLO_DIR.glob("*.py")}
        self.assertTrue(
            {
                "flat_index",
                "trivial_router",
                "fused_select",
                "kv_outer",
                "fused_decode",
                "page_align",
            }.issubset(vendored_modules)
        )

        for path in py_files:
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=rel)

            # License header compliance
            if path.is_relative_to(SEMBLO_DIR):
                self.assertIn("Preferred Networks, Inc.", text[:200], rel)
                self.assertIn("SPDX-License-Identifier: BSD-3-Clause", text[:200], rel)
                self.assertNotIn("Hygon Information Technology", text[:200], rel)
            else:
                self.assertIn("Hygon Information Technology Co., Ltd.", text[:200], rel)
                self.assertIn("SPDX-License-Identifier: Apache-2.0", text[:200], rel)

            # Zero noqa or generator marker comments
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type == tokenize.COMMENT:
                    self.assertNotIn("noqa", tok.string.lower(), f"{rel}:{tok.start[0]}")
                    self.assertNotIn("BEGIN HCU", tok.string, f"{rel}:{tok.start[0]}")
                    self.assertNotIn("END HCU", tok.string, f"{rel}:{tok.start[0]}")

            # Zero sys.path mutations
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr == "path"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "sys"
                ):
                    self.fail(f"unexpected sys.path access in {rel}:{node.lineno}")

                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(
                            top,
                            ("semblo", "vllm", "csb_sglang", "sglang_hcu_plugin"),
                            f"forbidden import {alias.name} in {rel}:{node.lineno}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if node.level == 0:
                        top = mod.split(".")[0]
                        self.assertNotIn(
                            top,
                            ("semblo", "vllm", "csb_sglang", "sglang_hcu_plugin"),
                            f"forbidden import from {mod} in {rel}:{node.lineno}",
                        )
                    elif path.is_relative_to(SEMBLO_DIR) and node.level == 1 and mod:
                        self.assertIn(
                            mod.split(".")[0],
                            vendored_modules,
                            f"dangling relative import .{mod} in {rel}:{node.lineno}",
                        )

    def test_cuda_fused_prepare_and_attention_only_scope(self):
        runtime_src = (CSB_DIR / "runtime.py").read_text(encoding="utf-8")
        shim_src = (CSB_DIR / "fa_shim.py").read_text(encoding="utf-8")
        self.assertIn("forward_prepare_cuda_fused", runtime_src)
        self.assertIn("wrapped_prepare_cuda_fused", runtime_src)
        self.assertIn("_pinned_cos_sin_cache", runtime_src)
        self.assertIn("_call_orig_rotary_safe", runtime_src)
        self.assertIn("rot.cos_sin_cache = orig_cache", runtime_src)
        self.assertIn("def hcu_flash_attn_varlen_func(", shim_src)
        # Ensure CSB stays strictly attention-only with zero private adapter/non-attention patches.
        for path in (CSB_DIR / "fa_shim.py", CSB_DIR / "runtime.py", CSB_DIR / "qwen3_5.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("hcu_adapter", alias.name)
                        self.assertNotIn("aiter", alias.name)
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn("hcu_adapter", mod)
                    self.assertNotIn("aiter", mod)
                    for alias in node.names:
                        self.assertNotIn(alias.name, ("Fp8LinearMethod", "fused_experts", "_shuffled"))


if __name__ == "__main__":
    unittest.main()
