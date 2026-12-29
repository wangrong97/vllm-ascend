# NOVA KV 量化集成到 vllm-ascend(伪量化精度验证版)

本文档说明 NOVA 算法(Spend Bits Where Queries Look: Attention-Aware KV-Cache Quantization)集成到 vllm-ascend、适配 DeepSeek-V4-Flash 模型的修改点,以及如何运行伪量化(fake quantization)精度测试。

## 1. 背景与目标

NOVA 原实现基于 SGLang v0.5.10(见 `/home/w00608002/work/nova-kv`),针对 GQA/MHA 模型的完整 K/V cache:
- **K 层**:QPCA 变换 + 分组 VQ(G=4,每组 256 个 fp8-e5m2 码字,需离线校准码本);
- **V 层**:正交旋转(校准 R_v)→ 分位 clip(0.92)→ per-token per-head 非对称 min-max INT2 → 输出逆旋转;
- **混合窗口**:共享 BF16 前缀(64 token)+ 每请求 BF16 近窗(256 token)+ 其余低比特页。

**DeepSeek-V4-Flash 的差异**:MLA/DSA 架构,KV cache 是每 token 一个压缩 latent 向量(512 维 = nope 448 + rope 64,单 KV 头,每 token 1024B bf16),没有逐 head 的 K/V。因此本集成将 latent 视作"单头 KV 行",移植 NOVA 的 **V 层量化语义**(旋转 + clip + 分组非对称 min-max INTn),旋转采用零校准的 Sylvester Hadamard(即 NOVA/quarot 的无校准回退旋转)。

**伪量化**:在 KV 写入路径做 quantize→dequantize round-trip,cache 仍存 BF16 —— 不省显存,只测量化对精度的影响(复刻 nova-kv 的 `sim_quant.py` 模式)。这是真量化池落地前的第一步验证。

## 2. 修改点

| 文件 | 修改 |
|---|---|
| `vllm_ascend/nova_kv/__init__.py` | 新增,导出 `maybe_fake_quant_kv` / `fake_quant_latent` |
| `vllm_ascend/nova_kv/fake_quant.py` | 新增,核心:Hadamard 矩阵构造与缓存、分位 clip、分组非对称 min-max INTn round-trip、懒加载配置(`_NovaConfig`) |
| `vllm_ascend/envs.py` | 注册 6 个 `VLLM_ASCEND_NOVA_*` 环境变量(遵循仓库 envs.py 规范) |
| `vllm_ascend/attention/dsa_attn_kv_plan.py` | `DsaAttnKvPlan.dsa_kv_compress_scatter` 入口插入一行 hook:scatter 前对 latent 做 `maybe_fake_quant_kv(x)` round-trip。该函数是 DSV4 全部 KV 写入(SWA latent 与压缩索引 KV)的收敛点,读路径零改动 |

未修改任何 kernel 与内存布局;未开启时 hook 为纯 no-op(一次函数调用 + 配置懒加载判断)。

## 3. 运行方法

### 3.1 基线(BF16,无量化)

```bash
bash run.sh    # 端口 9000, 模型名 dsv4
```

### 3.2 NOVA 伪量化

环境变量控制(在 `bash run.sh` 前注入),速查表:

| 变量 | 默认 | 说明 |
|---|---|---|
| `VLLM_ASCEND_NOVA_FAKE_QUANT` | `0` | 总开关 |
| `VLLM_ASCEND_NOVA_BITS` | `2` | `2`/`3`/`4`/`8`(INT 非对称 min-max);`vq`(分组 VQ);`fp8_*` 本机不可用 |
| `VLLM_ASCEND_NOVA_GROUP_SIZE` | `0` | 每 scale 组坐标数;`0` = 整行单 scale;`128` = 4 组/行 |
| `VLLM_ASCEND_NOVA_CLIP_RATIO` | `1.0` | 分位 clip(<1 启用;含 sort,cudagraph 捕获下建议保持 1.0) |
| `VLLM_ASCEND_NOVA_HADAMARD` | `1` | 512 阶 Sylvester Hadamard 旋转(QuaRot 式零校准旋转) |
| `VLLM_ASCEND_NOVA_SCOPE` | `all` | `all`=全部 latent 写入;`swa`=仅 SWA 主 KV;`compress`=仅压缩索引 KV |
| `VLLM_ASCEND_NOVA_DEBUG` | `0` | 每个新 cache tensor 首次写入时打印 tier 与 shape |
| `VLLM_ASCEND_NOVA_VQ_CODEBOOK` | 无 | VQ 码本路径(BITS=vq 时必填) |
| `VLLM_ASCEND_NOVA_VQ_COLLECT` | `0` | 采集模式(校准数据收集,须配 --enforce-eager) |
| `VLLM_ASCEND_NOVA_VQ_DUMP_DIR` | `/home/w00608002/weight/nova_vq` | 采集分片落盘目录 |

### 3.2.1 配置项详解

**`VLLM_ASCEND_NOVA_FAKE_QUANT`(默认 `0`)** — 总开关。
`0` 时 hook(`maybe_fake_quant_kv`)在 KV 写入路径上为纯 no-op,KV 以原始 BF16 写入,等价基线;`1` 时按其余配置对 latent 做 quantize→dequantize round-trip(存储仍 BF16,不省显存,只测精度)。配置在首个 KV 写入时懒加载一次。

**`VLLM_ASCEND_NOVA_BITS`(默认 `2`)** — 量化方式与位宽。
- `2`/`3`/`4`/`8`:均匀 INT 非对称 min-max 量化(SQ 路线)。每坐标量化到 N bit 电平:`q = clamp(round(x/scale + zero), 0, 2^N−1)`,还原 `(q−zero)·scale`。位宽越低误差越大,实测单调:INT2≈0.50 / INT3≈0.25 / INT4≈0.12 / INT8≈0.007(相对误差,随机数据标定);
- `vq`:分组 VQ 路线(nova K 层核心,G=4 分组 × 256 fp8-e5m2 码字 + per-token RMS,≈2.06 bit/coord)。须同时设置 `VQ_CODEBOOK`,且服务需 `--enforce-eager`(roundtrip 的兼容性详见 §5);
- `fp8_e4m3`/`fp8_e5m2`:本机 torch_npu 的 fp8 cast 内核受限(aclnnInplaceCopy 561103),当前显式报错,不可用。

**`VLLM_ASCEND_NOVA_GROUP_SIZE`(默认 `0`)** — INT 量化的分组大小,即多少个连续坐标共享一对 scale/zero。
512 维 latent 按 `group_size` 切组,每组独立做 min-max:组越小对局部数值范围适应性越好、误差越小(g128 误差 0.50 vs 整行单组 0.59),但真量化时每组需多存 2 个 fp32 scale/zero(伪量化不占存储,故默认实验取精度更优的 128)。`0` 表示整行 512 维一组,对应 nova 论文 V 层的 per-row 语义。**仅对 INT 路线生效,VQ 分组固定 G=4。**

**`VLLM_ASCEND_NOVA_CLIP_RATIO`(默认 `1.0`,即不 clip)** — 量化前的分位 clip。
`<1.0` 时对每行取 `|x|` 的第 ratio 分位作为阈值、clamp 后再量化(阈值 = `sort(|row|)[int(ratio·512)]`),抑制 outlier 撑大 min-max 范围;nova 论文 K 用 0.96 / V 用 0.92(校准标定)。**注意**:实现含 sort/quantile(主机侧不确定行为),与 ACL 图捕获的组合未验证,开启时建议配 `--enforce-eager`;基准测试默认 1.0。

**`VLLM_ASCEND_NOVA_HADAMARD`(默认 `1`)** — 量化前后的 Hadamard 旋转开关。
流程 `x → x@H → 量化/反量化 → @Hᵀ`,H 为 512 阶 Sylvester Hadamard(正交,2 的幂构造,进程内缓存复用)。作用:latent 能量分布各向异性(部分维度幅度大)时,直接量化会被 outlier 撑大量化范围;Hadamard 把能量摊平到全部维度,使每个量化电平利用均匀,显著降低误差——即 QuaRot 的核心思想,也是 nova 在没有 QPCA 校准旋转时的回退方案。**INT 与 VQ 路线共用此开关**;VQ 的码本采集→训练→推理三步必须保持同一 Hadamard 设置。

**`VLLM_ASCEND_NOVA_SCOPE`(默认 `all`)** — 量化作用范围(层间混合策略)。
hook 挂在 `dsa_kv_compress_scatter` 收敛点,DeepSeek-V4 有两类 KV 写入:`tier="swa"`(SWA 主 KV,注意力直接消费的 latent,[T,1,512] 三维写入)与 `tier="compress"`(DSA 压缩索引 KV,c4/c128 层的稀疏索引依据)。取值:
- `all`:两类都量化(最激进);
- `swa`:只量化 SWA 主 KV,索引 KV 保 BF16;
- `compress`:只量化压缩索引 KV,**SWA 主 KV 保 BF16**(当前基准采用的策略——主 KV 精度敏感保原样,粗粒度索引 KV 承担量化省显存,语义上对应 nova 混合窗口思想的层间版本)。

**`VLLM_ASCEND_NOVA_DEBUG`(默认 `0`)** — 每个 distinct cache tensor 首次经过 hook 时打印 tier 与 shape,用于核验层型分布(如 `tier=compress shape=(T,512)`)。

**`VLLM_ASCEND_NOVA_VQ_CODEBOOK`** — VQ 码本(`.pt`)路径,`BITS=vq` 时必填;未设置或加载失败时 VQ 自动禁用(服务照常,等价基线)。文件由 `train_vq.py` 产出,内含每个 cache ordinal 的 `[NG=128, K=256, G=4]` fp16 码本与旋转域 mean。**采集与推理必须用相同模型/并行配置**(ordinal 按 cache tensor 首现顺序映射);未训练到的 ordinal 自动保 BF16(安全回退)。

**`VLLM_ASCEND_NOVA_VQ_COLLECT`(默认 `0`)** — 校准采集模式。
`1` 时 hook 不量化,而是把通过 scope 过滤的 latent 拷贝到 CPU 攒批(按 cache tensor 分桶,每桶满 1024 行自动落一片 `latent_<ordinal>_<k>.pt`,不依赖 atexit)。**必须配 `--enforce-eager`**:采集的 D2H 拷贝是主机同步,ACL 图捕获中会报 `stream is captured` 直接崩溃。

**`VLLM_ASCEND_NOVA_VQ_DUMP_DIR`(默认 `/home/w00608002/weight/nova_vq`)** — 采集分片与码本的落盘目录(训练脚本 `--dump` 指向同一路径)。重新采集前应清掉旧 `latent_*.pt`,避免新旧分片混训。

示例 —— INT4、组 128、Hadamard 旋转、只量化 SWA 主 KV:

```bash
VLLM_ASCEND_NOVA_FAKE_QUANT=1 \
VLLM_ASCEND_NOVA_BITS=4 \
VLLM_ASCEND_NOVA_GROUP_SIZE=128 \
VLLM_ASCEND_NOVA_HADAMARD=1 \
VLLM_ASCEND_NOVA_SCOPE=swa \
bash run.sh
```

### 3.3 精度对比

```bash
python3 /home/w00608002/work/npu_comm_test/nova_eval.py --out /tmp/base.jsonl    # 基线服务
# 切换 nova 服务后:
python3 /home/w00608002/work/npu_comm_test/nova_eval.py --out /tmp/nova.jsonl
```

10 题固定问题集(事实/上下文记忆/数学/推理/代码),temperature=0,逐题对比答案与 token 数。

### 3.4 算子自测(不起服务)

```bash
python3 -I /home/w00608002/work/npu_comm_test/test_nova_fake_quant.py
# 覆盖: Hadamard 正交性、位宽单调性、分组细化、clip、空张量
```

## 4. 实测精度结果(2026-10-29,本机 910B×8)

配置:INT2/INT4,group=128,Hadamard=1,scope=all,clip=1.0。

| 题目 | 基线 tok | INT2 tok | INT4 tok | 关键事实(base/int2/int4) |
|---|---|---|---|---|
| ctx-kv(键值记忆) | 40 | 161 | 40 | ✓/✓/✓ |
| ctx-story(故事细节) | 48 | 66 | 44 | ✓/✓/✓ |
| knowledge | 72 | 138 | 71 | ✓/✓/✓ |
| translate | 72 | 112 | 40 | ✓/✓/✓ |
| math-eq | 108 | 151 | 58 | ✓/✓/✓ |
| listing | 229 | 179 | 204 | ✓/✓/✓ |
| identity | 71 | 85 | 37 | ✓/✓/✓ |
| reasoning(鸡兔) | 351 | 384 | 361 | ✓/**✗(截断)**/✓ |
| code(回文) | 265 | 384 | 384 | ✓/**✗(未出代码)**/✓ |

**结论**:
- **INT4 基本无损**:关键事实全对,输出长度与基线同量级;
- **INT2 退化可观察**:上下文/事实类题(直接读 KV)全部正确 —— KV 记忆本身保持;退化体现在长生成链路(推理/代码题生成冗长、384 token 截断未能给出最终代码),符合 2bit 激进量化的预期。NOVA 论文靠 VQ K 层 + 校准旋转 + 混合窗口弥补,见 §5 二期项。

## 5. VQ 方法(group-VQ,nova K 层核心)

`vllm_ascend/nova_kv/vq.py` + `train_vq.py` 移植了 nova 的分组 VQ:512 维 latent 旋转后按 **G=4 分组、每组 256 个码字**(索引 uint8,≈2.06 bit/coord),配 per-token RMS 归一;变换用 Sylvester Hadamard 替代需查询校准的 QPCA。

**三步工作流**(校准集 `calib_corpus_R9tau.jsonl`):

```bash
# ① 采集(服务以 collect 模式起, 对每条 text 只做 prefill; --enforce-eager 必须,
#    因采集的 D2H 拷贝在 ACL 图捕获中禁止同步)
VLLM_ASCEND_NOVA_FAKE_QUANT=1 VLLM_ASCEND_NOVA_VQ_COLLECT=1 \
VLLM_ASCEND_NOVA_SCOPE=compress VLLM_ASCEND_NOVA_VQ_DUMP_DIR=/home/w00608002/weight/nova_vq \
bash run.sh --enforce-eager
python3 /home/w00608002/work/npu_comm_test/nova_collect_corpus.py \
  --corpus /home/w00608002/weight/calib_corpus_R9tau.jsonl --n 240
# 停服(分片自动落盘: latent_<ordinal>_<k>.pt, 每片 1024 行)

# ② 离线训练(Lloyd k-means, ~2688 组 × 25 iters, NPU 上约 2 分钟)
python3 -m vllm_ascend.nova_kv.train_vq --dump /home/w00608002/weight/nova_vq \
  --out /home/w00608002/weight/nova_vq/codebook.pt --device npu:8

# ③ VQ 伪量化推理(--enforce-eager: roundtrip 含动态分块, 图捕获不安全)
VLLM_ASCEND_NOVA_FAKE_QUANT=1 VLLM_ASCEND_NOVA_BITS=vq \
VLLM_ASCEND_NOVA_SCOPE=compress \
VLLM_ASCEND_NOVA_VQ_CODEBOOK=/home/w00608002/weight/nova_vq/codebook.pt \
bash run.sh --enforce-eager
```

**实测**(2026-10-29,压缩 KV 21 层量化、SWA 主 KV 保 BF16):

| 方法 | 码率(bit/coord) | latent roundtrip 相对误差 | 10 题关键事实命中 |
|---|---|---|---|
| 基线 BF16 | 16 | 0 | 9/10 |
| 均匀 INT2(g128, scope=all) | 2 | 0.498 | 7/10 |
| 均匀 INT4(g128, scope=all) | 4 | 0.118 | 9/10 |
| **VQ(scope=compress)** | **2.06** | **0.189** | **8/10** |

- 同 ~2bit 码率下 VQ 误差不到均匀 INT2 的一半(nova 论文核心收益在本平台复现);
- `scope=compress`(只量化 DSA 压缩索引 KV、SWA 主 KV 保 BF16)是默认推荐策略:上下文/事实类全部正确,长生成链路(code 题)偶有拖长;
- 采集与推理必须用相同的模型/并行配置(cache→ordinal 映射按首现顺序);未训练的 ordinal 自动保 BF16(安全回退);
- 采集数据中存在 padding 垃圾行(nan 或 3e38 幅值),collector 与训练端已做双重过滤,roundtrip 计算域 clamp ±1e4 防溢出。

### 5.1 QPCA 变换(已实现,可选)

`train_vq.py --transform qpca` 提供 nova 的 QPCA 变换域(与 Hadamard 二选一,存于码本文件,roundtrip 自动分派):

```
M = Σ_Q^{1/2}·Cov(K)·Σ_Q^{1/2}   →  eigh 特征分解(降序)
fwd = Σ_Q^{1/2}·V(stratified 分组置换折进列, 每组跨整个特征谱)
inv = Vᵀ·Σ_Q^{-1/2}(严格逆: fwd@inv = I, 实测偏差 4.8e-7)
```

设计要点:roundtrip 是"变换→量化→**逆变换还原原空间**",attention 端零改动;变换域欧氏误差 ≈ attention-logit 失真(广义 Parseval),这正是 QPCA 的意义,无需像 nova 原版那样在线变换 Q。

```bash
# 训练 QPCA 域码本(Σ_Q=I 即 PCA 白化; --sigma-q 可加载 [D,D] 查询二阶矩做完整 QPCA)
python3 -m vllm_ascend.nova_kv.train_vq --dump <dump_dir> --out qpca_codebook.pt \
    --device npu:8 --transform qpca [--sigma-q sigma_q.pt]
```

**实测结论(真实压缩 KV,21 buckets)**:QPCA(Σ_Q=I)误差 **0.1887** vs Hadamard **0.1890**——**持平**。原因:Σ_Q=I 时 QPCA 退化为 PCA 白化,而白化收益被 k-means 码本的自适应性吸收(码本按变换域实际分布训练,域的选择不敏感);nova 论文中 QPCA 的真实收益来自 **Σ_Q 查询加权**(优化 logit 失真而非欧氏失真),这在 MLA/DSA 下查询与 latent 的交互在 attention kernel 内部完成、无法从 KV 写路径获取。**建议默认仍用 Hadamard**(零依赖),`--sigma-q` 留给二期构造出查询敏感度矩阵后启用完整 QPCA。

## 6. 限制与二期路线

1. **完整 QPCA(Σ_Q 查询加权)**:变换框架与 `--sigma-q` 接口已就绪(§5.1),缺 DSA 查询对 latent 的敏感度矩阵 [512,512] 的构造途径(kernel 侧 dump 或数值敏感度分析);
2. **混合窗口(token 级 bf16 前缀/近窗)未移植**:需要请求内 token 位置上下文,vllm 的写路径 hook 点拿不到,需在 model runner 层传递 per-token tier 掩码;当前以 `SCOPE=swa`(SWA 主 KV 量化、索引 KV 保 BF16)表达层间混合;
3. **校准旋转:数据自适应版本已支持**(§5.1 的 QPCA/PCA 白化,基于 latent dump 训练出 `fwd` 矩阵,实测与 Hadamard 持平,故默认仍用 Hadamard);nova 的 sst(V 侧 score 敏感度旋转)在 MLA 统一 latent 量化下无独立意义;查询加权的完整校准归第 1 条;
4. **真量化池(省显存)未实现**:低比特存储 + attention kernel 内反量化(NPU 侧需 npu_sparse_attn_sharedkv 支持量化格式或 A5 的 `kv_compress_epilog` 路径);
5. **fp8 伪量化**:torch_npu 的 fp8 cast 内核受限(aclnnInplaceCopy 561103),已显式报错;
6. clip(<1.0)含 sort,与 FULL_DECODE_ONLY 图捕获的兼容性未验证,建议测 clip 时加 `--enforce-eager`。

## 7. 实验数据:AISBench 基准矩阵(2026-11-02 收官)

### 7.1 实验设置

| 项 | 值 |
|---|---|
| 模型/服务 | DeepSeek-V4-Flash-0731-w8a8,DP=8(物理卡 8~15)+ EP,`max_model_len=133120`,`max-num-seqs=16`,mem-util 0.94,无投机解码,thinking 模式,三组均 **ACL 图模式(FULL_DECODE_ONLY)** |
| 评测工具 | AISBench 3.1(`ais_bench --models vllm_api_general_chat`,端口 9000),thinking 输出经 `extract_non_reasoning_content` 剥离后计分 |
| 采样 | temperature=1.0, top_k=20, top_p=1.0, max_out_len=131072, batch=32 |
| 矩阵 | 3 配置 × 5 数据集 × **5 遍** = 75 轮(`run_bench_matrix.sh` 编排,断点续跑) |
| 配置定义 | base=BF16;sq_int2=均匀 INT2(g128+Hadamard,仅压缩 KV);vq=分组 VQ(仅压缩 KV,§5 码本) |

### 7.2 最终精度表(accuracy,均值±标准差)

| 数据集 | base(BF16) | sq_int2(2bit 均匀) | vq(2.06bit) |
|---|---|---|---|
| aime2024(30 题) | 97.34±1.5 | 99.33±1.5 | **100.00±0.0** |
| gpqa(198 题) | 89.90±1.6 | 87.47±5.8* | **89.70±0.6** |
| gsm8k(1319 题) | 96.47±0.2 | 96.62±0.3 | 96.65±0.1 |
| humaneval(164 题) | 99.15±0.7 | 99.39±0.4 | 98.29±0.5 |
| math500(500 题) | 95.12±0.2 | 94.68±0.4 | 94.40±0.7 |

\* sq_int2 的 gpqa 明细 [77.27, 88.89, 89.39, 89.90, 91.92]:**77.27 为单遍离群**,其余 4 遍与 base 同分布(中位数 89.90 = base 中位数)。

### 7.3 结论

1. **VQ@2.06bit 端到端基本无损**:5 个数据集与 BF16 差异全部 ≤0.9 分(1~2 题),gpqa/gsm8k 完全持平,aime 满分——压缩 KV 上 ~2bit VQ 作为省显存方案精度可行;
2. sq_int2(均匀 INT2)同水平(gsm8k/humaneval 持平、math −0.44);两种量化方式的端到端差异在噪声量级(±1 题内),与"仅量化索引 KV、SWA 主 KV 保 BF16"的分层设计预期一致;
3. VQ(离线 roundtrip 误差 0.19)与 INT2(0.50)的误差差距未被端到端放大——索引 KV 的量化精度需求存在饱和点。

### 7.4 时长统计(编排日志时间戳解析)

| 配置 | 净评测时长 | 墙钟跨度 | 备注 |
|---|---|---|---|
| base | ~24.2 h | 10-29 20:15 → 10-31 17:57 | 分两段(humaneval 补跑) |
| sq_int2 | ~29.6 h | 10-30 17:33 → 11-02 03:27 | 含竞态补跑与两次验证打断重跑 |
| vq | ~24.3 h | 10-31 22:10 → 11-01 22:31 | **一次连续跑完** |

单遍平均:aime2024 37 min、gpqa 107 min(方差最大,77~147)、gsm8k 31 min、humaneval 39 min(含沙箱执行)、math500 52 min。量化 roundtrip 开销在总时长中不可见(瓶颈在 thinking 长生成)。

### 7.5 归档与生效证据

- 结果归档:`/home/w00608002/work/vllm-ascend/output/{base,sq_int2,vq}/`(各 25 遍 work-dir + 每遍日志 + 三份运行脚本)+ `summary_<时间戳>.md`(75 遍逐遍清单);
- 生效证据三层:①worker 日志 WARNING `[nova-kv] fake quant enabled: bits=2/vq ... scope=compress`(每配置 8 条,base 无输出);②`/tmp/nova_hook_active_<pid>` 懒加载标记文件;③env 注入痕迹(服务日志 45 处 upstream 提示);
- 复现:`bash /home/w00608002/benchmark/run_bench_matrix.sh`(断点续跑),单组见各归档目录内 `start_service_<cfg>.sh`。
