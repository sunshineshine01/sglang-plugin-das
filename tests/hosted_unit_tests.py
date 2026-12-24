# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate offline unit tests that can run on GitHub-hosted runners.

Run from the repository root with:

    PYTHONPATH=tests python -m xmlrunner hosted_unit_tests --output-file reports/junit.xml

This file is intentionally not named test_*.py: full unittest discovery must
not load the same cases again through this aggregate.
"""
from __future__ import annotations

import unittest

HOSTED_TEST_MODULES = (
    "test_adapter_modules",
    "test_aiter_act_quant_consumer",
    "test_audit_jit_resources",
    "test_aux_single_sender",
    "test_bf16_nn_weight_scope",
    "test_build_guide",
    "test_compare_saved_gsm8k",
    "test_cp_hicache_write_ack",
    "test_cp_prefix_consensus",
    "test_csb_attention",
    "test_deepep_decode_rails",
    "test_dsa_index_cache_provider",
    "test_eagle_sync_hook_removed",
    "test_eplb_hook_dispatch",
    "test_eplb_placement_v100",
    "test_fix_core",
    "test_fla_gdn_hooks_removed",
    "test_forward_mode_members",
    "test_gdn_source_fork_point",
    "test_gdn_ssm_replay",
    "test_generated_source_comments",
    "test_generation_validation",
    "test_glm52_recipe",
    "test_glm53_hcu_gemm_optional",
    "test_glm53_serve_defaults",
    "test_glm5_review_regressions",
    "test_hcu_host_pool_ptrs",
    "test_hcu_mla_page_size",
    "test_hcu_runtime",
    "test_hook_guard",
    "test_hook_target_owner",
    "test_hook_target_resolvability",
    "test_hunyuan_method_hooks",
    "test_hyv4_prefill_cp",
    "test_kda_prefill_graph_capability",
    "test_kimi_k3_situ_fp8",
    "test_kpool_paged_query_dtype",
    "test_kpool_prefill_bcg_break",
    "test_kv_cache_builder_parity",
    "test_l0_migration_headers",
    "test_ltx_vae",
    "test_mamba_checkpoint_locks",
    "test_method_sync_preflight",
    "test_migration_execution",
    "test_migration_plan",
    "test_minimax_m31_cp_candidates",
    "test_mqa_request_split",
    "test_owned_model_registry",
    "test_pd_kv_storage",
    "test_pd_prefill_inflight_consensus",
    "test_pd_transfer_namespace",
    "test_plugin_layout",
    "test_prefill_request_parity",
    "test_python_equivalence",
    "test_qsa_complete_prefill",
    "test_qsa_fused_select",
    "test_qwen38_dpep_launch",
    "test_qwen3_5_hook_removed",
    "test_qwen4_kv_fp4",
    "test_qwen4_moe_act_quant_fusion",
    "test_qwen4_prefill_policy",
    "test_qwen4_serve_defaults",
    "test_reconstruct_sglang_das",
    "test_register_without_device",
    "test_runtime_closure",
    "test_runtime_owned_sources",
    "test_runtime_validation",
    "test_score_saved_gsm8k",
    "test_tool_contracts",
    "test_topk_runner_backend_binding",
    "test_tp_worker_generation_parity",
    "test_w8a8_int8_ignored_layers",
    "test_window_cache_init_prefetch_threshold",
)


def load_tests(
    loader: unittest.TestLoader,
    standard_tests: unittest.TestSuite,
    pattern: str | None,
) -> unittest.TestSuite:
    return loader.loadTestsFromNames(HOSTED_TEST_MODULES)
