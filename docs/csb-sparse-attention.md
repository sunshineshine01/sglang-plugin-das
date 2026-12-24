# CSB (Coarse Semantic Blocks) 稀疏预填充注意力使用与验证指南

> **本文用途**：说明 `hcu_sglang.layers.attention.csb` 跨平台（海光 BW1101 `gfx938` 144 GiB 与 BW1000 `gfx936` 64 GiB）稀疏预填充注意力优化的架构设计、支持模型、配置开关、一键回退方式及实测性能/精度汇总。开发变更记录见 [hcu_sglang 开发迁移记录](hcu-sglang-development.md)，第三方来源登记见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

## 1. 概述与架构

**CSB（Coarse Semantic Blocks）** 基于论文 [*Coarse Semantic Blocks for Efficient Training-Free Sparse Attention*](https://arxiv.org/abs/2611.04313)（Sosuke Kobayashi, Shoichiro Yamaguchi, Seiya Tokui, Preferred Networks, arXiv:2611.04313），在 `Qwen3.5` / `Qwen3.6` / `Qwen3.8` 混合架构（GDN 线性注意力 + Full-Attention）的长上下文预填充阶段，对 Full-Attention 层按球面 k-means 语义分块，仅对每个 Query 选出的 Top-K 语义块（默认预算 `K = L / 16`）执行 `kv_outer` 反向索引稀疏注意力，实现免训练（training-free）的端到端长上下文 TTFT 加速。

核心运行路径（默认 `CSB_MODE=prefill_hybrid`）：

```mermaid
flowchart LR
    A[Qwen3_5 Full-Attention Forward] --> B{HCU_CSB_ENABLE=1 ?}
    B -- 否（默认） --> C[原生 Dense FA3 / 零开销直通]
    B -- 是 --> D{EXTEND 且 L >= min_prefill_len?}
    D -- 否（Decode / 短上下文） --> C
    D -- 是 --> E[Pre-RoPE Key 球面 k-means 分块]
    E --> F[稠密前缀 + theta-select + kv_outer 稀疏计算]
    F --> G[写回 SGLang 原生 KV Pool 并释放瞬态缓冲]
    G --> H[Decode 走原生 FA3 + HIP Graph / MTP]
```

- **默认关闭、零侵入零开销**：未设置 `HCU_CSB_ENABLE=1`（或 `CSB_ENABLED=1`）时，`hcu_sglang.layers.attention.csb.register_hooks()` 直接返回，不导入 `torch`/`triton`/`sglang`，不注册任何 Hook，与原基线完全一致。
- **纯注意力层范围、零非注意力副作用**：开启 `HCU_CSB_ENABLE=1` 后，仅挂载于 `Qwen3_5AttentionDecoderLayer` 的 Full-Attention 前向，**不修改** Linear、MoE、Dense MLP、GDN 或 `hcu_adapter` 私有实现。
- **单开关即时回退**：取消 `HCU_CSB_ENABLE`（或置 `0`）即可一键回退至原生 Dense FA3 基线。
- **跨平台 HCU 适配**：
  - **BW1101（`gfx938`，144 GiB）**：自动启用 FP8 E4M3 预填充匹配原生 FA3 KV 池。
  - **BW1000（`gfx936`，64 GiB）**：通过 `fa_shim.py` 提供 64 KB LDS 安全启动参数与 HCU FlashAttention varlen/paged-KV 适配（64 GiB 超长上下文 250K 所需的非注意力显存分块/int32 保护与 `adapter-das#417` MoE 原地重排分别独立跟踪，不与本开关隐式捆绑）。

## 2. 支持模型与硬件矩阵

| 维度 | 当前支持与已验证范围 |
|---|---|
| 模型架构 | `Qwen3_5MoeForConditionalGeneration`、`Qwen3_5ForConditionalGeneration`、`Qwen3_5MoeForCausalLM`、`Qwen3_5ForCausalLM` |
| 已验证模型 | `Qwen3.5-35B-A3B`、`Qwen3.6-35B-A3B`、`Qwen3.6-27B`、`Qwen3.8-27B` |
| 权重精度 | `BF16`、Block-`FP8`（BW1101）、Channel-`INT8` W8A8（BW1000） |
| 并行与推理模式 | `TP=1`、`TP=2`、`DP=2/TP=1`、`PP=2`、MTP 投机解码（`TP=1`/`TP=2`）、`K=L/16` 与 `K=L/32` 预算 |
| 硬件平台 | 海光 BW1101（`gfx938`，144 GiB HBM）、海光 BW1000（`gfx936`，64 GiB HBM） |
| 上下文范围 | 2K 短文本自动回落（100% 稠密等价）、64K / 128K / 250K 长上下文加速 |

## 3. 配置与环境变量

| 环境变量 | 兼容别名 | 默认值 | 说明 |
|---|---|---|---|
| `HCU_CSB_ENABLE` | `CSB_ENABLED` | `0`（关闭） | 显式设为 `1` 启用 CSB；取消或设为 `0` 一键回退原生 FA3 |
| `CSB_MODE` | — | `prefill_hybrid` | `prefill_hybrid`（零常驻显存，Decode 走原生 FA3/HIP Graph）或 `full_graph`（静态 Arena，单请求 CSB Decode） |
| `CSB_MIN_PREFILL_LEN` | `CSB_ENGAGE_ABOVE_TOKENS` | `49152` | 触发 CSB 的最小 Prefill 长度；低于该阈值自动走原生稠密路径 |
| `CSB_TOPK_DIVISOR` | `CSB_BUDGET_DIVISOR` | `16` | 稀疏预算 `K = max(256, L // divisor)`（如 `16` 或 `32`） |
| `CSB_TARGET_TOKENS` | — | 未设置 | 显式覆盖固定稀疏 Token 预算 `K` |
| `CSB_NUM_CLUSTERS` | — | `128` | 球面 k-means 聚类数 `C`（需为 32 的正倍数） |
| `CSB_BLOCK_SIZE` | `CSB_PAGE_SIZE` | `64` | Paged FA 页大小（HCU 需为 64 的正倍数） |
| `CSB_KV_DTYPE` | — | `fp8_e5m2` | 静态 Arena / 缓存 KV 精度：`fp8_e5m2` 或 `bf16` |
| `CSB_USE_FP8_PREFILL` | `CSB_PREFILL_FP8` | `auto` | `auto` 在 `gfx938` 且 KV 池为 `float8_e4m3fn` 时启用 FP8 预填充；可显式设 `1`/`0` |
| `CSB_PREFILL_CHUNK_SIZE` | `CSB_Q_CHUNK` | `8192` | Prefill Query 分块大小（`>= 64`） |
| `CSB_ROUTING_KEYS` | — | `pre` | 聚类路由键空间：`pre`（Pre-RoPE，论文默认）或 `post` |
| `CSB_DEBUG` | — | `0` | 设为 `1` 输出每层 Prefill/Decode 路由调试日志 |

## 4. 跨模块叠加约定、边界与稳定性保护

### 4.1 与 `hisparse` 及 `models/qwen/qwen3_5.py` 的共存与互斥约定

| 对比模块 | 注册点与 Hook 类型 | 目标模型 / 层 | 与 CSB 的关系 |
|---|---|---|---|
| `hcu_sglang.layers.attention.csb` | `Qwen3_5{Moe,}For{ConditionalGeneration,CausalLM}.__init__`（`HookType.AFTER`） | `Qwen3.5` / `Qwen3.6` / `Qwen3.8` 的 `Qwen3_5AttentionDecoderLayer`（实例层包装） | 本模块，仅在 `HCU_CSB_ENABLE=1` 且 `EXTEND` 长度 `>= CSB_MIN_PREFILL_LEN` 时介入 Full-Attention |
| `hcu_sglang.hisparse` / `layers/attention/hisparse.py` / `models/minimax_m31_hisparse.py` | `ModelRunner`、`KVCacheConfigurator`、`DecodeCudaGraphRunner.capture_prepare`（`AROUND` / `AFTER`）及 `current_dsa` 后端 | DeepSeek / GLM DSA（`current_dsa`）与 MiniMax M3.1 | **目标模型与层类型严格正交、不在同一注意力层叠链**；不建议在 Qwen3.5 上同时开启 `--enable-hisparse` 与 `HCU_CSB_ENABLE=1`（若同时配置，二者按各自模型架构独立生效/跳过，不会互相覆盖） |
| `hcu_sglang.models.qwen.qwen3_5` | `Qwen3_5AttentionDecoderLayer.self_attention`、`forward_prepare_cuda_fused`（`HookType.AROUND`） | `Qwen3.5` / `Qwen3.6` / `Qwen3.8` | **安全共存**：`AROUND` 钩子作用于类方法；CSB 在模型 `__init__` 后的实例级捕获已包装的绑定方法并包装 `self_attention` / `attn.forward` / `rotary_emb.forward` / `forward_prepare_cuda_fused`，短上下文与全部 Decode 步骤直接委派至原绑定方法，完整保留原有 `AROUND` 链路与融合核 |

### 4.2 注意力内部稳定性保护与非注意力边界

1. **CSB Prefill 原地输出复用**：在 `runtime.py` 的逐块 `kv_outer` 预填充中原地复用连续 `q_post` 缓冲，降低长上下文预填充瞬态显存峰值。
2. **SGLang `1.0.0` `cos_sin_cache` UAF/VMFault 保护**：在 `CSBLayerRuntime.attach` 固定 `self._pinned_cos_sin_cache`，并在 `runtime.py`（`_call_orig_rotary_safe`）中通过 `try/finally` 恢复原始 `fp32` `rot.cos_sin_cache` 引用，防止 SGLang `1.0.0` `mrope.py` 临时 `to(dtype)` 覆盖释放已被 Decode HIP Graph 固化的设备指针而触发 KFD VMFault 或 RoPE 错乱。
3. **非注意力平台适配边界**：本模块**严格限定于注意力层**，不对 Linear、MoE、Dense MLP、GDN 或 `hcu_adapter` 私有函数打热补丁。BW1000（64 GiB）在 250K 单次预填充下涉及的非注意力显存分块、Block-FP8 W8A16 线性层与 int32 偏移保护按独立 PR 另行立项评审；BW1000 Channel-INT8 `TP=2` MoE 原地重排显存优化由 `adapter-das#417` 承接。

## 5. 端到端预热 A/B 实测性能与精度汇总（SGLang `1.0.0`）

所有测试均在 **`sglang==1.0.0`（`sglang:1.0.0.dev0-20261222-2204`，Python 3.12.12，PyTorch `2.13.0+dtk2610`，`hcu-adapter` 激活）** 下通过原生入口 `hcu = hcu_sglang:register` 配对比较 Native Dense FA3 与 CSB（`CSB_MODE=prefill_hybrid`，默认 `K=L/16`，含 `TP=2` 的 `K=L/32` 预算对比；`2K` 短上下文 176/176 全量校验 100% 稠密回落）。双平台共完成 **176 组配置**（BW1101 96 组 + BW1000 80 组），CSB 全矩阵异构大海捞针（NIAH）召回 **`1,432/1,432`（100.00%）**，总体 NIAH `2,766/2,768`（99.93%）。

> **测量条件说明**：BW1101（`gfx938`，144 GiB）直接运行纯净 CSB 注意力路径（不依赖 64 GiB 低显存补丁）；BW1000（`gfx936`，64 GiB）250K 全矩阵数据在同机叠加配套的 64 GiB 非注意力显存分块补丁与 MoE 原地重排修复（`adapter-das#417` / 后续独立 PR）下采集，两侧 Native 与 CSB 在完全一致的底座条件下配对 A/B 对比。

### 5.1 BW1101（`gfx938`，144 GiB）— 96 组全量配置（BF16 + Block-FP8），CSB NIAH 840/840（100%）

| 模型 | 精度 | 拓扑 | 128K TTFT（Native → CSB） | 128K 加速 | 250K TTFT（Native → CSB） | 250K 加速 | 250K Decode（tok/s） | NIAH |
|---|---|---|---|---:|---|---:|---:|:---:|
| Qwen3.5-35B-A3B | BF16 | TP=1 | 20.10s → 19.87s | 1.01× | 44.38s → 38.22s | **1.16×** | 41.4 → 41.1 | 100% |
| Qwen3.5-35B-A3B | BF16 | TP=2 | 11.36s → 11.02s | 1.03× | 25.11s → 22.20s | **1.13×** | 65.5 → 65.2 | 100% |
| Qwen3.5-35B-A3B | BF16 | TP=2 (K=L/32) | 11.36s → 10.84s | 1.05× | 25.11s → 21.56s | **1.16×** | 65.5 → 65.2 | 100% |
| Qwen3.5-35B-A3B | BF16 | TP=2+MTP | 11.74s → 11.34s | 1.04× | 26.06s → 23.09s | **1.13×** | 118.1 → 116.8 | 100% |
| Qwen3.5-35B-A3B | BF16 | DP=2/TP=1 | 20.21s → 19.08s | 1.06× | 44.62s → 37.95s | **1.18×** | 41.3 → 41.4 | 100% |
| Qwen3.5-35B-A3B | BF16 | PP=2 | 20.09s → 19.06s | 1.05× | 44.40s → 37.72s | **1.18×** | 37.6 → 37.9 | 100% |
| Qwen3.5-35B-A3B | FP8 | TP=1 | 18.56s → 17.15s | 1.08× | 40.66s → 33.99s | **1.20×** | 14.9 → 14.9 | 100% |
| Qwen3.5-35B-A3B | FP8 | TP=1+MTP | 18.85s → 17.82s | 1.06× | 42.45s → 35.96s | **1.18×** | 28.4 → 29.0 | 100% |
| Qwen3.5-35B-A3B | FP8 | TP=2 | 10.76s → 10.30s | 1.04× | 23.19s → 20.18s | **1.15×** | 24.4 → 24.4 | 100% |
| Qwen3.5-35B-A3B | FP8 | TP=2 (K=L/32) | 10.76s → 10.15s | 1.06× | 23.19s → 19.63s | **1.18×** | 24.4 → 24.4 | 100% |
| Qwen3.5-35B-A3B | FP8 | TP=2+MTP | 11.06s → 10.68s | 1.04× | 24.19s → 21.13s | **1.14×** | 60.8 → 58.0 | 100% |
| Qwen3.5-35B-A3B | FP8 | DP=2/TP=1 | 18.15s → 17.14s | 1.06× | 40.58s → 33.93s | **1.20×** | 14.9 → 14.9 | 100% |
| Qwen3.5-35B-A3B | FP8 | PP=2 | 18.23s → 17.20s | 1.06× | 40.70s → 34.09s | **1.19×** | 14.4 → 14.4 | 100% |
| Qwen3.6-35B-A3B | BF16 | TP=1 | 8.88s → 7.87s | 1.13× | 22.79s → 16.13s | **1.41×** | 47.9 → 47.7 | 100% |
| Qwen3.6-35B-A3B | BF16 | TP=2 | 5.43s → 5.11s | 1.06× | 13.07s → 10.18s | **1.28×** | 80.8 → 80.9 | CSB 28/28 (Native 27/28) |
| Qwen3.6-35B-A3B | BF16 | TP=2 (K=L/32) | 5.43s → 4.97s | 1.09× | 13.07s → 9.58s | **1.36×** | 80.8 → 80.8 | 100% |
| Qwen3.6-35B-A3B | BF16 | TP=2+MTP | 5.68s → 5.32s | 1.07× | 13.89s → 10.97s | **1.27×** | 146.5 → 150.7 | 100% |
| Qwen3.6-35B-A3B | BF16 | DP=2/TP=1 | 8.87s → 7.84s | 1.13× | 22.74s → 16.15s | **1.41×** | 47.9 → 47.9 | 100% |
| Qwen3.6-35B-A3B | BF16 | PP=2 | 8.91s → 7.90s | 1.13× | 22.77s → 16.12s | **1.41×** | 43.5 → 43.6 | 100% |
| Qwen3.6-35B-A3B | FP8 | TP=1 | 8.02s → 7.00s | 1.15× | 21.15s → 14.35s | **1.47×** | 48.8 → 48.8 | 100% |
| Qwen3.6-35B-A3B | FP8 | TP=1+MTP | 8.38s → 7.41s | 1.13× | 22.33s → 15.79s | **1.41×** | 62.9 → 62.2 | 100% |
| Qwen3.6-35B-A3B | FP8 | TP=2 | 5.12s → 4.80s | 1.07× | 12.53s → 9.78s | **1.28×** | 81.3 → 80.8 | CSB 28/28 (Native 27/28) |
| Qwen3.6-35B-A3B | FP8 | TP=2 (K=L/32) | 5.12s → 4.57s | 1.12× | 12.53s → 8.96s | **1.40×** | 81.3 → 81.0 | 100% |
| Qwen3.6-35B-A3B | FP8 | TP=2+MTP | 5.38s → 4.94s | 1.09× | 13.20s → 10.25s | **1.29×** | 155.7 → 155.3 | 100% |
| Qwen3.6-35B-A3B | FP8 | DP=2/TP=1 | 7.93s → 6.98s | 1.14× | 20.97s → 14.46s | **1.45×** | 49.1 → 49.1 | 100% |
| Qwen3.6-35B-A3B | FP8 | PP=2 | 7.97s → 6.99s | 1.14× | 21.05s → 14.43s | **1.46×** | 44.3 → 44.4 | 100% |
| Qwen3.6-27B | BF16 | TP=1 | 39.17s → 36.92s | 1.06× | 88.44s → 72.88s | **1.21×** | 9.0 → 9.0 | 100% |
| Qwen3.6-27B | BF16 | TP=2 | 21.56s → 20.59s | 1.05× | 47.70s → 40.56s | **1.18×** | 24.3 → 24.4 | 100% |
| Qwen3.6-27B | BF16 | TP=2 (K=L/32) | 21.56s → 20.19s | 1.07× | 47.70s → 39.15s | **1.22×** | 24.3 → 24.4 | 100% |
| Qwen3.6-27B | BF16 | TP=2+MTP | 21.99s → 21.16s | 1.04× | 49.34s → 41.98s | **1.18×** | 54.8 → 56.9 | 100% |
| Qwen3.6-27B | BF16 | DP=2/TP=1 | 39.28s → 36.85s | 1.07× | 88.38s → 72.88s | **1.21×** | 9.1 → 9.1 | 100% |
| Qwen3.6-27B | BF16 | PP=2 | 39.32s → 36.91s | 1.07× | 88.61s → 72.96s | **1.21×** | 8.8 → 8.8 | 100% |
| Qwen3.6-27B | FP8 | TP=1 | 27.22s → 24.87s | 1.09× | 65.40s → 49.81s | **1.31×** | 26.9 → 26.8 | 100% |
| Qwen3.6-27B | FP8 | TP=1+MTP | 28.03s → 25.66s | 1.09× | 67.82s → 52.39s | **1.29×** | 48.2 → 48.8 | 100% |
| Qwen3.6-27B | FP8 | TP=2 | 15.79s → 14.98s | 1.05× | 37.02s → 29.92s | **1.24×** | 41.8 → 42.0 | 100% |
| Qwen3.6-27B | FP8 | TP=2 (K=L/32) | 15.79s → 14.65s | 1.08× | 37.02s → 28.61s | **1.29×** | 41.8 → 42.0 | 100% |
| Qwen3.6-27B | FP8 | TP=2+MTP | 16.32s → 15.46s | 1.06× | 38.45s → 31.24s | **1.23×** | 90.0 → 95.9 | 100% |
| Qwen3.6-27B | FP8 | DP=2/TP=1 | 27.20s → 24.81s | 1.10× | 65.34s → 49.79s | **1.31×** | 26.9 → 26.9 | 100% |
| Qwen3.6-27B | FP8 | PP=2 | 27.23s → 24.80s | 1.10× | 65.41s → 49.72s | **1.32×** | 25.6 → 25.6 | 100% |
| Qwen3.8-27B | BF16 | TP=1 | 40.00s → 36.98s | 1.08× | 89.13s → 73.39s | **1.21×** | 9.0 → 9.0 | 100% |
| Qwen3.8-27B | BF16 | TP=2 | 21.82s → 20.64s | 1.06× | 48.09s → 40.73s | **1.18×** | 24.4 → 24.4 | 100% |
| Qwen3.8-27B | BF16 | TP=2 (K=L/32) | 21.82s → 20.24s | 1.08× | 48.09s → 39.23s | **1.23×** | 24.4 → 24.4 | 100% |
| Qwen3.8-27B | BF16 | TP=2+MTP | 22.05s → 21.21s | 1.04× | 49.51s → 42.17s | **1.17×** | 57.4 → 56.8 | 100% |
| Qwen3.8-27B | BF16 | DP=2/TP=1 | 39.36s → 36.94s | 1.07× | 88.90s → 73.31s | **1.21×** | 9.0 → 9.1 | 100% |
| Qwen3.8-27B | BF16 | PP=2 | 39.33s → 36.92s | 1.07× | 88.90s → 73.24s | **1.21×** | 8.9 → 8.8 | 100% |
| Qwen3.8-27B | FP8 | TP=1 | 27.88s → 24.87s | 1.12× | 65.73s → 50.28s | **1.31×** | 26.8 → 26.9 | 100% |
| Qwen3.8-27B | FP8 | TP=1+MTP | 28.20s → 25.66s | 1.10× | 68.32s → 52.65s | **1.30×** | 47.7 → 50.5 | 100% |
| Qwen3.8-27B | FP8 | TP=2 | 15.97s → 15.02s | 1.06× | 37.19s → 30.04s | **1.24×** | 42.0 → 42.1 | 100% |
| Qwen3.8-27B | FP8 | TP=2 (K=L/32) | 15.97s → 14.75s | 1.08× | 37.19s → 28.78s | **1.29×** | 42.0 → 42.0 | 100% |
| Qwen3.8-27B | FP8 | TP=2+MTP | 16.31s → 15.56s | 1.05× | 38.59s → 31.50s | **1.23×** | 102.6 → 107.9 | 100% |
| Qwen3.8-27B | FP8 | DP=2/TP=1 | 27.37s → 24.97s | 1.10× | 65.96s → 50.43s | **1.31×** | 27.0 → 26.9 | 100% |
| Qwen3.8-27B | FP8 | PP=2 | 27.45s → 24.88s | 1.10× | 66.02s → 50.20s | **1.32×** | 25.5 → 25.7 | 100% |

> 注：BW1101 全矩阵中 CSB 路径 NIAH **840/840（100.00%）**；Native 路径 NIAH `790/792`（99.75%），仅 `Qwen3.6-35B-A3B` `TP=2` 在 `250k_c4` 4 并发下 BF16 与 FP8 各出现 1 条 Native 漏检（已在纯 `HCU_CSB_ENABLE=0` 基线复现，属原生基线行为，同场景下 CSB 均 100% 命中）。

### 5.2 BW1000（`gfx936`，64 GiB）— 80 组全量配置（BF16 + Channel-INT8 W8A8），NIAH 1,136/1,136（100%）

| 模型 | 精度 | 拓扑 | 128K TTFT（Native → CSB） | 128K 加速 | 250K TTFT（Native → CSB） | 250K 加速 | 250K Decode（tok/s） | NIAH |
|---|---|---|---|---:|---|---:|---:|:---:|
| Qwen3.5-35B-A3B | BF16 | TP=2 | 33.45s → 9.95s | 3.36× | 105.59s → 19.78s | **5.34×** | 12.9 → 12.9 | 100% |
| Qwen3.5-35B-A3B | BF16 | TP=2 (K=L/32) | 33.45s → 9.69s | 3.45× | 105.59s → 18.46s | **5.72×** | 12.9 → 12.9 | 100% |
| Qwen3.5-35B-A3B | BF16 | TP=2+MTP | 35.76s → 12.69s | 2.82× | 114.73s → 29.01s | **3.95×** | 11.1 → 10.9 | 100% |
| Qwen3.5-35B-A3B | BF16 | PP=2 | 63.36s → 16.98s | 3.73× | 206.90s → 34.39s | **6.02×** | 12.4 → 12.3 | 100% |
| Qwen3.5-35B-A3B | Channel-INT8 | TP=1 | 55.10s → 8.46s | 6.52× | 190.27s → 17.93s | **10.61×** | 13.1 → 13.1 | 100% |
| Qwen3.5-35B-A3B | Channel-INT8 | TP=1+MTP | 60.08s → 13.36s | 4.50× | 208.44s → 36.00s | **5.79×** | 7.1 → 6.8 | 100% |
| Qwen3.5-35B-A3B | Channel-INT8 | TP=2 | 29.35s → 5.94s | 4.94× | 98.80s → 11.93s | **8.28×** | 13.0 → 13.0 | 100% |
| Qwen3.5-35B-A3B | Channel-INT8 | TP=2 (K=L/32) | 29.35s → 5.76s | 5.10× | 98.80s → 11.08s | **8.91×** | 13.0 → 13.0 | 100% |
| Qwen3.5-35B-A3B | Channel-INT8 | TP=2+MTP | 31.93s → 8.60s | 3.71× | 107.67s → 21.13s | **5.10×** | 11.1 → 10.8 | 100% |
| Qwen3.5-35B-A3B | Channel-INT8 | DP=2/TP=1 | 55.09s → 8.42s | 6.54× | 190.70s → 17.81s | **10.71×** | 13.1 → 13.1 | 100% |
| Qwen3.5-35B-A3B | Channel-INT8 | PP=2 | 55.23s → 8.41s | 6.57× | 191.43s → 17.86s | **10.72×** | 12.6 → 12.6 | 100% |
| Qwen3.6-35B-A3B | BF16 | TP=2 | 33.03s → 9.88s | 3.34× | 105.25s → 19.51s | **5.39×** | 12.9 → 12.9 | 100% |
| Qwen3.6-35B-A3B | BF16 | TP=2 (K=L/32) | 33.03s → 9.61s | 3.44× | 105.25s → 18.30s | **5.75×** | 12.9 → 12.9 | 100% |
| Qwen3.6-35B-A3B | BF16 | TP=2+MTP | 35.77s → 12.61s | 2.84× | 114.75s → 28.80s | **3.99×** | 11.1 → 11.2 | 100% |
| Qwen3.6-35B-A3B | BF16 | PP=2 | 63.16s → 16.85s | 3.75× | 205.99s → 33.80s | **6.09×** | 12.4 → 12.4 | 100% |
| Qwen3.6-35B-A3B | Channel-INT8 | TP=1 | 55.16s → 8.36s | 6.60× | 190.44s → 17.78s | **10.71×** | 13.1 → 13.1 | 100% |
| Qwen3.6-35B-A3B | Channel-INT8 | TP=1+MTP | 60.03s → 13.51s | 4.44× | 208.52s → 36.08s | **5.78×** | 7.2 → 7.2 | 100% |
| Qwen3.6-35B-A3B | Channel-INT8 | TP=2 | 29.32s → 5.92s | 4.95× | 98.33s → 11.86s | **8.29×** | 13.0 → 13.0 | 100% |
| Qwen3.6-35B-A3B | Channel-INT8 | TP=2 (K=L/32) | 29.32s → 5.74s | 5.11× | 98.33s → 11.05s | **8.90×** | 13.0 → 13.0 | 100% |
| Qwen3.6-35B-A3B | Channel-INT8 | TP=2+MTP | 31.98s → 8.59s | 3.72× | 108.88s → 21.05s | **5.17×** | 10.9 → 12.0 | 100% |
| Qwen3.6-35B-A3B | Channel-INT8 | DP=2/TP=1 | 55.10s → 8.39s | 6.57× | 190.46s → 17.78s | **10.71×** | 13.1 → 13.1 | 100% |
| Qwen3.6-35B-A3B | Channel-INT8 | PP=2 | 55.14s → 8.41s | 6.56× | 190.78s → 17.82s | **10.71×** | 12.6 → 12.7 | 100% |
| Qwen3.6-27B | BF16 | TP=2 | 24.17s → 18.82s | 1.28× | 69.20s → 38.00s | **1.82×** | 31.6 → 31.6 | 100% |
| Qwen3.6-27B | BF16 | TP=2 (K=L/32) | 24.17s → 18.27s | 1.32× | 69.20s → 35.54s | **1.95×** | 31.6 → 31.6 | 100% |
| Qwen3.6-27B | BF16 | TP=2+MTP | 25.32s → 19.69s | 1.29× | 70.17s → 40.49s | **1.73×** | 69.8 → 69.6 | 100% |
| Qwen3.6-27B | BF16 | PP=2 | 48.72s → 33.29s | 1.46× | 129.70s → 69.32s | **1.87×** | 13.5 → 13.4 | 100% |
| Qwen3.6-27B | Channel-INT8 | TP=1 | 38.37s → 25.17s | 1.52× | 117.07s → 53.05s | **2.21×** | 24.8 → 24.7 | 100% |
| Qwen3.6-27B | Channel-INT8 | TP=1+MTP | 43.21s → 26.74s | 1.62× | — | — | 60.7 → 59.5 (128K) | 100% |
| Qwen3.6-27B | Channel-INT8 | TP=2 | 21.44s → 15.19s | 1.41× | 57.53s → 30.55s | **1.88×** | 39.9 → 39.8 | 100% |
| Qwen3.6-27B | Channel-INT8 | TP=2 (K=L/32) | 21.44s → 15.08s | 1.42× | 57.53s → 28.72s | **2.00×** | 39.9 → 40.0 | 100% |
| Qwen3.6-27B | Channel-INT8 | TP=2+MTP | 22.26s → 15.95s | 1.40× | 64.92s → 33.36s | **1.95×** | 89.5 → 81.7 | 100% |
| Qwen3.6-27B | Channel-INT8 | DP=2/TP=1 | 41.22s → 25.27s | 1.63× | 118.75s → 53.55s | **2.22×** | 24.8 → 24.7 | 100% |
| Qwen3.6-27B | Channel-INT8 | PP=2 | 41.63s → 25.22s | 1.65× | 113.92s → 53.19s | **2.14×** | 23.3 → 23.4 | 100% |
| Qwen3.8-27B | BF16 | TP=2 | 24.17s → 18.91s | 1.28× | 64.33s → 38.05s | **1.69×** | 31.6 → 31.5 | 100% |
| Qwen3.8-27B | BF16 | TP=2 (K=L/32) | 24.17s → 18.34s | 1.32× | 64.33s → 35.78s | **1.80×** | 31.6 → 31.6 | 100% |
| Qwen3.8-27B | BF16 | TP=2+MTP | 25.39s → 19.80s | 1.28× | 67.41s → 40.76s | **1.65×** | 78.9 → 82.4 | 100% |
| Qwen3.8-27B | BF16 | PP=2 | 47.68s → 33.70s | 1.41× | — | — | 13.9 → 14.0 (128K) | 100% |
| Qwen3.8-27B | Channel-INT8 | TP=1 | 40.70s → 25.33s | 1.61× | 111.62s → 53.87s | **2.07×** | 24.7 → 24.8 | 100% |
| Qwen3.8-27B | Channel-INT8 | TP=1+MTP | 41.32s → 26.92s | 1.53× | — | — | 56.5 → 62.1 (128K) | 100% |
| Qwen3.8-27B | Channel-INT8 | TP=2 | 20.65s → 15.45s | 1.34× | 62.38s → 30.75s | **2.03×** | 40.5 → 40.6 | 100% |
| Qwen3.8-27B | Channel-INT8 | TP=2 (K=L/32) | 20.65s → 14.70s | 1.40× | 62.38s → 28.73s | **2.17×** | 40.5 → 40.5 | 100% |
| Qwen3.8-27B | Channel-INT8 | TP=2+MTP | 21.86s → 16.03s | 1.36× | 65.05s → 33.19s | **1.96×** | 83.0 → 91.8 | 100% |
| Qwen3.8-27B | Channel-INT8 | DP=2/TP=1 | 41.11s → 25.41s | 1.62× | 122.03s → 53.76s | **2.27×** | 24.7 → 24.8 | 100% |
| Qwen3.8-27B | Channel-INT8 | PP=2 | 39.54s → 25.38s | 1.56× | 112.21s → 53.55s | **2.10×** | 23.2 → 23.3 | 100% |

> 注：
> 1. BW1000（`gfx936`）无原生 FP8 硬件指令，量化权重统一采用海光官方 `Channel-INT8 (W8A8)`（`hygon/*-Channel-INT8-w8a8`）。硬件原生 LightOp W8A8 INT8 与 AITER INT8 MoE 极大压缩了线性层与 MoE 耗时，使 `O(L²)` Full-Attention 成为绝对瓶颈，CSB 在 250K 场景下将 MoE 35B-A3B 加速至 **8.28×–10.72×**（双并发 `250k_c2` 最高 **10.76×**），Dense 27B 加速至 **1.88×–2.27×**，全矩阵 NIAH **1,136/1,136（100.00%）**。
> 2. BW1000 64 GiB 单卡上 27B/35B BF16 权重（~54–70 GiB）需双卡 `TP=2` 或 `PP=2`；27B Channel-INT8 `TP=1+MTP` 因 64 GiB 显存预算在 64K/128K 档完成配对实测（`1.62×` / `1.53×`，NIAH 100%）；`Qwen3.8-27B` BF16 `PP=2` 在 `--mem-fraction-static 0.58` 下通过 64K/128K（`1.41×`，NIAH 100%），250K 档超出 0.71 GiB（同架构 `Qwen3.6-27B` BF16 `PP=2` 在 `--mem-fraction-static 0.52` 下完整通过 250K 与 `250k_c2`，**1.87×**，NIAH 100%）。

## 6. 启动示例与验证清单

### 6.1 启动命令示例

```bash
# 1) 单卡 TP=1（推荐长上下文预填充场景）
HCU_CSB_ENABLE=1 CSB_MODE=prefill_hybrid CSB_MIN_PREFILL_LEN=49152 \
  hcu-sglang-serve --model-path "$MODEL_PATH" \
  --attention-backend fa3 --tp-size 1 --page-size 64 \
  --chunked-prefill-size -1 --max-prefill-tokens 262144

# 2) 双卡 TP=2（含可选 MTP）
HCU_CSB_ENABLE=1 CSB_MODE=prefill_hybrid CSB_MIN_PREFILL_LEN=49152 \
  hcu-sglang-serve --model-path "$MODEL_PATH" \
  --attention-backend fa3 --tp-size 2 --page-size 64 \
  --chunked-prefill-size -1 --max-prefill-tokens 262144 \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4

# 3) 双卡 DP=2 / TP=1
HCU_CSB_ENABLE=1 CSB_MODE=prefill_hybrid CSB_MIN_PREFILL_LEN=49152 \
  hcu-sglang-serve --model-path "$MODEL_PATH" \
  --attention-backend fa3 --dp-size 2 --tp-size 1 --page-size 64 \
  --chunked-prefill-size -1 --max-prefill-tokens 262144

# 4) 双卡 PP=2 / TP=1
HCU_CSB_ENABLE=1 CSB_MODE=prefill_hybrid CSB_MIN_PREFILL_LEN=49152 \
  hcu-sglang-serve --model-path "$MODEL_PATH" \
  --attention-backend fa3 --pp-size 2 --tp-size 1 --page-size 64 \
  --chunked-prefill-size -1 --max-prefill-tokens 262144

# 5) 一键回退至原生 Dense FA3 基线（取消或置 0）
HCU_CSB_ENABLE=0 hcu-sglang-serve --model-path "$MODEL_PATH" --attention-backend fa3 ...
```

> **SGLang `1.0.0` 部署提示**：
> - 在 64 GiB BW1000 上建议追加 `--cuda-graph-backend-prefill disabled`，并结合拓扑调节 `--mem-fraction-static`（如 `TP=2` 用 `0.62–0.70`、`PP=2` 用 `0.52–0.60`）。
> - PyTorch `2.13.0+dtk2610` 下请勿设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（可能触发早期 OOM）。
> - SGLang `1.0.0` 使用 `--dp-size 2` 时建议省略 `--tokenizer-worker-num`，避免 Uvicorn 多 worker 重启循环。

### 6.2 纯开关 `HCU_CSB_ENABLE=0` vs `1` 独立对照参考

在 `sglang==1.0.0` + `Python 3.12.12` + `PyTorch 2.13.0+dtk2610` + `hcu-adapter` 激活环境下，通过原生入口 `hcu = hcu_sglang:register` 完成双平台配对 A/B 验证（`HCU_CSB_ENABLE=0` vs `HCU_CSB_ENABLE=1`）：

| 硬件平台 | 模型与拓扑 | 2K 旁路 | ~118K–128K NIAH (Native → CSB) | ~250K–256K NIAH (Native → CSB) | 精度 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **BW1101**（`gfx938`，144 GiB） | `Qwen3.6-35B-A3B` BF16 `TP=2` | PASS（`0.223s`） | `7.843s → 5.582s`（**1.41×**） | `28.385s → 12.704s–12.805s`（**2.22×–2.23×**） | **100%** |
| **BW1000**（`gfx936`，64 GiB） | `Qwen3.5-35B-A3B` BF16 `TP=2` | PASS（`0.448s`） | `35.548s → 9.905s`（**3.59×**） | `107.420s → 20.840s`（**5.15×**，零 OOM） | **100%** |

### 6.3 离线验证命令

```bash
python3 ci/l0_gate.py
python3 -m unittest tests/test_csb_attention.py -v
PYTHONPATH=tests python3 -m unittest hosted_unit_tests -v
python3 -S -c "import hcu_sglang; import hcu_sglang.layers.attention.csb; print('COLD_IMPORT_OK')"
```

## 7. 参考文献与相关入口

- 论文：Sosuke Kobayashi, Shoichiro Yamaguchi, Seiya Tokui, *Coarse Semantic Blocks for Efficient Training-Free Sparse Attention*, [arXiv:2611.04313](https://arxiv.org/abs/2611.04313)
- [hcu_sglang 开发迁移记录](hcu-sglang-development.md)
- [协作流程与评审清单](contributing.md)
- [CI 与质量门禁](ci.md)
- [第三方与外部来源清单](../THIRD_PARTY_NOTICES.md)
