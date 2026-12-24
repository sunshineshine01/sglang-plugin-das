# MiniMax-H3 BF16 视频推理与复测

适用范围为 SGLang 1.0.0、Python 3.12、PyTorch 2.13、DTK 26.10、单机 8 张 gfx938，FL2VA，TP1、SP8、Ulysses 8、Ring 1。模型使用 BF16，稀疏注意力内部使用 INT8。需预先安装配套 adapter 和 sgl_kernel、vendor FA、提供 NHD INT8 接口的 spas_sage_attn 以及 cache-dit 1.5.1。

## 构建与运行

在仓库根目录构建带 gfx938 QK 内核的插件。将独立配置包 H3-GEMM-config.zip 解压到 examples/minimax_h3，保留 optimization_configs 目录。也可以将 H3_ROCBLAS_DIR 指向已解压的 new/config/library_gpu6 绝对路径。该目录首次运行时需要可写权限。

```bash
HCU_BUILD_H3_GFX938=1 python -m pip install --no-deps --no-build-isolation .
export H3_MODEL=/models/MiniMax-H3
bash examples/minimax_h3/run.sh
```

仅在八卡可用时运行。脚本不检查占用。脚本先发一次 5 秒预热，再按三个固定种子各生成 5 秒及 10 秒样本。分辨率为 1344×768，24 fps，50 步。默认结果在当前目录的 h3-wheel-results 下，使用 H3_OUT 可覆盖。客户端每 6 秒轮询，计时排除权重加载、预热和下载。

## 分派与回退

- SGLANG_HCU_H3_VIDEO 默认关闭。脚本设置 qk,sparge，可在脚本中只保留一项或改为空字符串。未命中布局与并行条件时调用传入的原函数。可在 audit 下核对各时间步的插件计数。
- qk 针对每卡 4720 或 9184 个 token 的 BF16 打包 QKV，融合 QK RMSNorm 与 RoPE。sparge 在 Ulysses 通信后对有效段调用 topk=0.5 的稀疏注意力，10 秒样本末尾 36 个填充 token 单独执行 FA。
- Cache-DiT 由请求设置阈值 0.04，前 4 步预热，至多连续复用 1 步。关闭缓存需同步修改请求参数。稀疏化、量化和缓存都可能影响生成结果。
- BF16 GEMM 沿用框架线性层。脚本用 ROCBLAS_TENSILE_LIBPATH 指向独立配置，在 adapter-das 的 examples/minimax_h3 下可离线检查规则。配置、模型、wheel 和测试输出均不入库。
