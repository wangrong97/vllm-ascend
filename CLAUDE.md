# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**IMPORTANT**: 上游贡献规范（环境变量集中 `envs.py`、热路径禁 `tensor.item()`、patch 架构约束、Conventional Commits + `git commit -s` sign-off）见 [AGENTS.md](AGENTS.md)，改动 `vllm_ascend/` 前必读。

## 本仓库定位

vllm-ascend 工作 fork，当前分支 `overthinking_feat_test_vq2a8_v0.3_op2`，在 **8×Ascend NPU（aarch64，无 CUDA）** 上做两件事：

1. **VQ2A8（W2A8）推理**：DeepSeek-V4-Flash（272B，256 路由专家 MoE）的 VPTQ 量化权重（专家 W2 gs32 + 激活 A8）DP8/EP8 起服与评测；
2. **OverThinking 抑制（p50c）**：对量化权重做闭式权重编辑，抑制重复推理（`tools/overthinking/`）。

量化权重生产链在**兄弟仓库** `../VPTQ`（分支 `pr_w00608002_vptq_deepseek_moe_w2a8`，有自己的 CLAUDE.md）：Hessian 采集 → VQ 量化 → v3 导出；本仓库负责 repack → 起服 → 评测 → 编辑。权重与数据在 `/mnt/share/w00608002/weights/`（DEPLOY 权重、v3 量化 ckpt、Hessian）与 `/mnt/share/w00608002/weight/vq2a8-eval-data`（evalscope 离线数据包）。

**环境注意**：本机存在周期性 killer（约 20-25 分钟杀一次任务），所有长任务脚本均为看门狗 + 幂等落盘设计（`$STATE/*.done` 断点续跑），新写长任务脚本须遵守同一模式。若 `import vllm_ascend` / `import vptq` 失败（容器重置后），使用 `dsv4-env-restore` skill 一键恢复 editable 安装与 .pth。

## 常用命令

```bash
# 起服（PD 混部 DP8+EP8；MODEL/PORT/MODE/MAX_SEQS 走环境变量）
MODEL=<deploy_dir> PORT=9000 MODE=graph MAX_SEQS=32 bash run_w2a8_dp8_ep8.sh
#   MODE=graph(默认): prefill eager + decode 捕图 B1(整图路由行容量硬编码 8,只能捕 [1];
#   batch>1 的 decode 步自动落 eager); 评测大并发用 MODE=eager MAX_SEQS=32

# 精度评测（evalscope 1.12.0,gpqa Diamond 198 + aime25 30,thinking,
#   t=1/top_p=1/seed=0,--repeats N,--max-tokens 131072;详见 docs/vq2a8/vq2a8_accuracy.md）
bash tools/tests/run_vq2a8_evalscope_accuracy.sh --target vq2a8 --port 9000 ...

# 测试 / lint（上游约定,见 AGENTS.md）
pytest -sv tests/ut/ops/test_prepare_finalize.py::test_prepare_inputs
bash format.sh ci        # 全文件类型 lint(含 markdownlint),push 前必跑

# 权重工具
python3 tools/repack_vq2a8_non_routed.py --source <v3目录> --output <deploy目录> --quantize-fp8
python3 tools/inspect_vq2a8_checkpoint.py ...   # ckpt 体检
```

## 架构

### VQ2A8 量化推理（本 fork 核心新增）

- `vllm_ascend/quantization/methods/w2a8/`：gs32 W2A8 方法族。`vq2a8_gs32_contract.py` 是**硬约束入口**：`--quantization vq2a8` 的 additional-config 块必须为空（非空直接 ValueError），执行模式只由 `enforce_eager` / `compilation_config` 决定（eager+NONE 或 FULL_DECODE_ONLY，其余组合报错）。gs32 内核随 `vllm_ascend_C` 打包（`mixed_w2_w4_..._down_weight_nz` 算子）。
- `vllm_ascend/ops/fused_moe/vq2a8_gs32*.py`：MoE 路由/激活的 gs32 路径；`vllm_ascend/quantization/vq2a8_gs32_runtime.py` 运行时装配。
- **ckpt ABI**：`out_dim_scale` 低 13 位必须为 0（scale13zero 截断，与官方 20261113 对齐）；存量 v3 用 `../convert_v3_scale13zero.py` 转换后重 repack。格式规范见 `docs/vq2a8/vq2_mixed_gs32_export_spec_20261112.md`（source v3：VQ2 主格式 + MXFP4 热点回退字段）。
- 文档索引在 `docs/vq2a8/`（精度/吞吐/CI/巡检各一篇）。

### OverThinking 抑制（tools/overthinking/）

p50c 闭式权重编辑，**量化域口径**（探针/采集/编辑全部针对量化后 DEPLOY 权重，不回稠密 BF16）。五步：探针 teacher-forced 前向 → 残差尾窗平均得 δ → 层/专家打分（q = u·(W₂·Δa)，拐点默认 max-distance）→ 神经元 TopK 列 → `W₂ ← W₂ − α·u·cᵀ` 写回（α 默认 6，输出目录带 `-a<α>` 后缀）。工具链：

1. `build_probes_aime.py`（S3，需服务在跑）→ `probes.json`（4 对 valid/repeat）
2. `quant_measure.py`（S7-measure，离线逐层反量化前向，43 层约 35min，逐序列断点）→ `probe_stats.pt` + `score.json`
3. `p50c_apply.py edit`（S7-edit，按 score.json 编辑 w2，保持 VQ2/MXFP4 原格式）→ 输出 1103 平铺布局，**必须 repack 后才能起服**

完整原理与命令见 `tools/overthinking/README.md` 与 `../OverThinking抑制算法.md`。

### 自动化编排

- `tools/night_vptq/`：launch → supervisor（60s 重拉 + 熔断 autofix）→ main 三层夜间流水线。
- 工作区根目录（`../`）的 `night_a5.sh`、`run_aime128k_compare.sh`、`wait_*.sh` 是跨仓库总控（等 8 卡 HBM 空闲 → 起服 → 评测 → 对比），均靠 `$STATE/*.done` 幂等续跑；实验台账在 `../NIGHT_EXPERIMENT.md` 与各 `SESSION_CONTEXT_*.md`。

## 关键约定

- 改完代码及时 `git commit -s` + push 到 origin（本机环境会被周期性重置，远程是唯一持久备份）。
- 起服前确认 8 卡 HBM 空闲（`npu-smi info`，全部 <10GB）；停服用 `pkill -9 -f vllm` 后须确认端口与 HBM 释放。
- 评测口径改动（预算/数据集/repeats）必须另建基线，不与旧结果直接比。
