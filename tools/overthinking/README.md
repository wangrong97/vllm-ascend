# OverThinking 抑制(p50c)—— W2A8 量化域挂载(2026-12-07 版)

把《OverThinking抑制算法.md》的闭式权重编辑挂到 vq2a8(W2A8)推理链上。
**量化域口径**:探针、激活采集、编辑目标全部围绕量化后的 DEPLOY 权重
(与 S4 评测同一份),不再以稠密 BF16 为测量基准。

## 原理(五步)

1. 探针(4 对:valid=最短正常收尾,repeat=最长带循环签名)做一次
   teacher-forced 前向(量化权重域);
2. 各残差边界尾窗(T_u=36)平均 → 四对(repeat−valid)等权平均 → δ;
   层 ℓ 的方向 u = unit(δ[下一层 ffn 输入]);
3. 目标打分 q = u·(W₂·Δa),取最大 top=2 个 (层,专家);
4. 神经元打分 s_j = Δa_j(T_s=24 窗)·(uᵀW₂[:,j]),每目标 TopK 64 列;
5. 写回 W₂ ← W₂ − α·u·cᵀ(α=6,选中列沿 u 投影 × −5)。

## 工具清单(本目录)

| 文件 | 职责 |
|---|---|
| `build_probes_aime.py` | S3:离线 aime25 题 × 量化服务采样 4 条 → valid/repeat 配对 → probes.json(判据:最长 ≥ 最短 × 1.3) |
| `quant_measure.py` | S7-measure:DEPLOY 逐层反量化 BF16 前向,采激活/残差统计 + 打分 → probe_stats.pt + score.json |
| `p50c_apply.py` | S7-edit:按 score.json 编辑 w2,保持原格式(spec 3.1 VQ2 / MXFP4)写回 → OT_V3 |

## 流程(S3 → S7)

```bash
OT=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8/tools/overthinking
DEPLOY=/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8
AIME=/mnt/share/w00608002/weight/vq2a8-eval-data/datasets/evalscope_aime25-1ba5a6210508ab46ed4a3ed90a0fc111

# ---- 1) S3 探针(需量化服务在 :9000 运行)----
python3 $OT/build_probes_aime.py \
    --aime-arrow "$AIME" --port 9000 --out probes.json
#   产物:probes.json — 4 对 {prefix, valid, repeat}
#   行为:每题采样 4 条(temperature 1.0,max_tokens 4096),
#        文本 = reasoning + content;最短→valid,最长→repeat;
#        判据:最长 ≥ 最短 × 1.3 才记为有效对(否则换备选题重采,
#        耗尽仍记录并标注弱对);逐题落盘断点(probes.json.partial)。

# ---- 2) S7-measure 量化域采集(无需服务,直接读 DEPLOY)----
python3 $OT/quant_measure.py \
    --deploy "$DEPLOY" --probes probes.json \
    --work ./ot_work --device npu
#   产物:ot_work/probe_stats.pt + score.json(q 排名)
#   逐序列断点(probe_stats.partial);43 层约 35min。

# ---- 3) S7-edit 编辑写回 ----
python3 $OT/p50c_apply.py edit \
    --ckpt /mnt/share/w00608002/weights/quant/dsv4-final-ct32x32-vq2a8-block32-v3 \
    --hessian-dir /mnt/share/w00608002/weights/hessians/DeepSeek-V4-Flash-calibR9-block32-rot \
    --work ./ot_work --output <OT_V3 新目录>
#   输出 1103 平铺布局;需 repack 后起服。

# ---- 4) 部署编辑后权重 ----
python3 tools/repack_vq2a8_non_routed.py --source <OT_V3> \
    --output <OT_DEPLOY 新目录> --quantize-fp8
MODEL=<OT_DEPLOY> bash run_w2a8_dp8_ep8.sh
```

## build_probes_aime.py 参数

| 参数 | 默认 | 含义 |
|---|---|---|
| `--aime-arrow` | (必填) | 离线包 aime25 arrow 目录(评测同源) |
| `--port` | 9000 | 量化服务端口 |
| `--out` | (必填) | probes.json 输出路径 |
| `--pairs` | 4 | 探针对数(取题数) |
| `--samples` | 4 | 每题采样条数(配对候选) |

## 参数(quant_measure / p50c_apply)

| 参数 | 默认 | 含义 |
|---|---|---|
| `--tu/--ts` | 36/24 | 方向/层打分 与 神经元打分 的尾窗 |
| `--top` | 2 | 保留编辑目标数 L |
| `--cols` | 64 | 每目标列数 k |
| `--alpha` | 6 | 写回剂量(投影 × −5) |
| `--layer-limit` | 无 | 冒烟用:quant_measure 只跑前 N 层 |

## 关键设计(2026-12-07 定稿)

* **量化域采集**:DEPLOY(S4 同款)逐层反量化成 BF16 填 vendored 模型
  前向——激活/残差反映量化模型真实内部状态;打分投影的 W2 同取量化域。
* **spec 3.1 直写**:edit 保持原格式(VQ2 竖条打包 + scale13zero 截断 /
  MXFP4),与 native DecodeW2Lut 逐位一致,不再走 MXFP4 回退的绕路。
* **w2 输入取量化域近似**:vllm fused native 算子内部拿不到(A8 后
  int8),反量化前向的 w2 输入落在 BF16 编辑域,与 requantize 同域。

## 局限(诚实清单)

* 常数沿用 Qwen3.5-0.8B 取值,272B 首跑需核对(可 CLI 调整);
* 反量化前向不模拟激活 A8 量化(噪声 ~0.4%,对方向/列排名影响小);
* 编辑后请做生成质量回归(S7.5 对话验证 + S8 输出长度/准确率对比)。
