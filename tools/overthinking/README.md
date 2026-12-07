# OverThinking 抑制(p50c)—— W2A8 真实权重挂载

把《OverThinking抑制算法.md》的闭式权重编辑挂到 vq2a8(W2A8)推理链上:
量化后的 W2A8 checkpoint **不再回退 BF16 重建**,选中专家的 w2 直接在
v3 格式内改写为 MXFP4 回退编码。

## 原理(五步)

1. 8 条前缀对齐探针(4 对:偶=有效续写,奇=重复续写)做一次
   teacher-forced 前向;
2. 各残差边界尾窗(T_u=36)平均 → 四对(重复−有效)等权平均 → δ;
   层 ℓ 的方向 u = unit(δ[下一层 ffn 输入])(读到本层写入的状态);
3. 目标打分 q = u·(W₂·Δa),取最大 top=2 个 (层,专家);
4. 神经元打分 s_j = Δa_j(T_s=24 窗)·(uᵀW₂[:,j]),每目标 TopK 64 列;
5. 写回 W₂ ← W₂ − α·u·cᵀ(α=6,选中列沿 u 投影 × −5)。

## 挂载方式(本工具的关键设计)

**编辑路径绕开 VQ 解码/重编码**(intra-tile 布局约定未与运行时内核
终验,不冒险),改走 v3 原生支持的 MXFP4 回退:

```
w2_dense(原始域,来自稠密 BF16 源)
   → − α·u·cᵀ                (p50c 编辑,原始域)
   → @ wrap_rotation(2048)    (进 wrap 域,分块 32 Hadamard seed 0)
   → ceil_x(7.25) MXFP4 编码   (标准 E2M1 网格 + E8M0 尺度)
   → 替换该专家 w2 三字段(vq2)为两字段(mxfp4)
```

* 未选中的全部张量**字节级原样落盘**(load→save 逐层复制);
* 坐标系自洽:wrap 部署下残差流保持原始域(运行时对 MoE 输入做 x@R
  再乘存储的 W@R),故 u 直接作用于原始域 w2,编辑后旋转编码;
* 代价:被编辑的 ≤2 个专家 w2 从 ~2bit 变 ~4.2bit —— 现网本就有 2759
  个 w2_mxfp4 回退在跑,运行时路径成熟,体积/质量影响可忽略。

## 依赖与目录

* `VPTQ_REPO` 环境变量(默认 `/mnt/share/w00608002/work/VPTQ/VPTQ`):
  measure 借用其 vendored 纯 torch 模型与流式 loader(官方 0731 推理
  模型需要 tilelang 内核);
* `--src` 稠密 BF16 源:`quantize_dsv4_final.sh prepare` 的产物
  (`.../weights/DeepSeek-V4-Flash-0731-bf16-dense`);
* `--ckpt` v3 导出:`export_vq2a8` 或 1103 系列导出目录。

## 用法

```bash
# 1) 采集探针(重复续写建议取自当前 W2A8 服务变长的真实输出)
cp probes.example.json probes.json   # 填入 4 对真实文本
python tools/overthinking/p50c_apply.py measure \
    --src <稠密BF16源> --probes probes.json --work ./ot_work

# 2) 查看 score.json 的 q 排名,确认后编辑
python tools/overthinking/p50c_apply.py edit \
    --src <稠密BF16源> --ckpt <v3导出> --work ./ot_work \
    --output <新v3目录>

# 3) 部署:用新目录重启服务
MODEL=<新v3目录> bash run_w2a8_dp8_ep8.sh
```

## 参数(默认 = 文档在 Qwen3.5-0.8B 上的取值)

| 参数 | 默认 | 含义 |
|---|---|---|
| `--tu/--ts` | 36/24 | 方向/层打分 与 神经元打分 的尾窗 |
| `--top` | 2 | 保留编辑目标数 L |
| `--cols` | 64 | 每目标列数 k |
| `--alpha` | 6 | 写回剂量(投影 × −5) |

272B 上首跑建议:先 measure 看 q 排名分布再决定 edit;编辑后做
A/B 评测(`eval_w2a8.sh`,对比平均输出长度与 gpqa/aime 成绩)。

## 局限(诚实清单)

* 常数沿用 0.8B 模型取值,272B 首跑需核对(可 CLI 调整);
* measure 在稠密 BF16 源上测量(文档口径:原始模型);若要在量化后
  权重上测量,需先解决 v3 intra-tile 布局与运行时内核的终验;
* 未含下游验证 —— 编辑后请做生成质量回归(输出长度分布 + 准确率)。
