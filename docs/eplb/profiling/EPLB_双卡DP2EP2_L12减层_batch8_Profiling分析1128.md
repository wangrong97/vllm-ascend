# EPLB 双卡减层 A/B Profiling 分析报告（优化后实现验证）

> 数据源: `output/d2_ab_levels_1128/{off,dyn_opt}/`（D rank 0 = dp0/ep0, 卡 4, 2026-11-28 采集）
> 配置: 双卡(4,5) DP2×EP2 · L12 减层 identity 模型(硬链) · FULL_DECODE_ONLY decode 图 · **vllm 服务侧并发 8**（运行 seqs 总数; DP2 每 rank decode batch ≈ 4, 图桶命中 4）· gsm8k perf 变体 × 64 条（输出全打满 512 token）
> 代码: `11c58de3d`（层次1 ring 累计 + 层次2 融合算子已实现，开关尚在；dyn_opt=默认组合）。
> 后续 `9daa25c9f`/`ebac8e724` 将开关与 plan-only 删除，优化后实现成为唯一形态——本报告即该唯一形态的基线验证。
> 解析工具: `torch_npu.profiler.analyse` + `tools/eplb/eval/analyze_d2_ab_traces.py`（流式 dequeue 事件扫描，两组各 1.36GB trace_view.json）

---

## 目录

1. [数据源与解析方法](#1-数据源与解析方法)
2. [客户端指标对比](#2-客户端指标对比)
3. [迁移活动统计](#3-迁移活动统计)
4. [逐阶段设备算子对比](#4-逐阶段设备算子对比)
5. [TPOT 增量归因](#5-tpot-增量归因)
6. [与 1125 全量 legacy 形态对比](#6-与-1125-全量-legacy-形态对比)
7. [legacy per_step 路径 wedge 发现](#7-legacy-per_step-路径-wedge-发现)
8. [结论与后续](#8-结论与后续)

---

## 1. 数据源与解析方法

### 采集配置

| 项 | 说明 |
| --- | --- |
| 硬件/并行 | 卡 4,5（Ascend950DT），DP2×EP2（256 专家 → 每 rank 128） |
| 模型 | identity-v3-export **L12 减层**（43→12 层，硬链构建，`make_reduced_model.py`；输出为乱码，仅性能用途） |
| 执行形态 | 单实例 FULL_DECODE_ONLY decode 图 + eager 分块 prefill，`MAX_LEN=8192`，非 PD |
| 负载 | `gsm8k_gen_0_shot_cot_str_perf` × 64 条（ais_bench `--host-port 9003`） |
| **服务侧并发** | **8 个运行 seqs**（serve 日志 `Running:` 稳态 4+4, 瞬时 5+3）；每 rank decode batch ≈ 4，图桶 `[1,2,4,8..]` 命中 4；客户端 in-flight 恒 8 → 服务侧并发即 8 |
| 输出长度 | **两组 64 条全部打满 512**（减层模型不吐 EOS）→ decode 步数严格一致，A/B 无长度混杂 |
| 组别 | `off`（EPLB 关闭）vs `dyn_opt`（ring 累计 + 融合算子 + 真实搬运，swap-only R=0） |
| profiling | `/start_profile` → 64 条压测 → `/stop_profile`；dp0 rank trace 各 3566/3644 文件 |
| 采集编排 | `tools/eplb/eval/d2_ab_group.sh`（wedge 快速守卫 + HBM 回落门禁） |

### 解析口径（重要校准）

沿用 1127 报告的 dequeue 事件分类，但**本报告用组间差值而非绝对值归因**。原因：off 组（无 EPLB）交叉校准发现，`aclnnGather` / `aclnnRemainderTensorScalar` / `aclnnInplaceFillScalar` / `aclnnInplaceZero` 在 off 组也有同量级计数——它们主要是**模型自身 MLA indexer / 框架**的算子。1127 报告的"EPLB:xxx"绝对值标签在低基数场景下混入了框架噪声；本次两组同负载同轨迹，**差值才是 EPLB 的真实增量**。

另一关键口径事实：**decode 图内的算子不产生独立 dequeue 事件**。证据：

- `aclnnGather` 两组计数完全相同（18908 = 18908）——dyn_opt 的 log2phy gather 在图内回放，不可见；
- 融合核 `_record_expert_tokens_kernel` 仅 204 次可见（≈ eager prefill/非图步的执行次数），若图内可见应为 12 层 × ~4569 步 ≈ 5.5 万次。

因此"每步 μs"差值中来自图内记账算子的部分被低估，实际由客户端 TPOT 差值兜底反映（见 §5）。

---

## 2. 客户端指标对比

| 指标 | off | dyn_opt | Δ | Δ% |
| --- | --- | --- | --- | --- |
| TPOT avg | **14.2 ms** | **14.5 ms** | **+0.3 ms** | **+2.1%** |
| TPOT min / median / p99 | 12.9 / 14.3 / 14.7 | 13.5 / 14.6 / 14.8 | +0.6 / +0.3 / +0.1 | — |
| ITL avg | 14.6 ms | 14.9 ms | +0.3 ms | +2.1% |
| ITL p90 / p99 | 15.1 / 28.8 ms | 15.5 / 29.3 ms | +0.4 / +0.5 | — |
| TTFT avg | 129.7 ms | 129.4 ms | −0.3 ms | −0.2% |
| E2EL avg | 7373.5 ms | 7514.7 ms | +141 ms | +1.9% |
| 输出吞吐 | 69.53 tok/s | 68.18 tok/s | −1.35 | −1.9% |
| 压测时长 | 59.0 s | 60.1 s | +1.1 s | +1.9% |

要点：

- **开了动态 EPLB + 真实搬运后 TPOT 仅 +2.1%**，且分布形状几乎不变（p99 差 0.1ms）——开销是**均匀型**的，没有引入突发停顿（对比 v2 同步 flush 时代 ITL p90 29→55ms、100–300ms 停顿 ×10.6 的突发形态）。
- ITL p99 ≈ 29ms（约 2× TPOT）两组相同——来自 batch 组建边界的固有停顿，与 EPLB 无关。
- TTFT 不变（prefill 路径零侵入）。
- 步数：off 4575 步 / dyn_opt 4569 步（窗口 65.0s / 66.3s）——输出全打满 512 保证了两组 decode 轨迹几乎逐位对齐。

---

## 3. 迁移活动统计

dyn_opt 全程（warmup + profiling 窗口）真实迁移**确实发生且规模可观**，排除了"EPLB 没真跑"的可能：

| 项 | 值 |
| --- | --- |
| 完成迁移的周期 | 46 |
| 实际搬运 moves | **3802 applied / 0 failed** |
| 单周期峰值 | 90 moves |
| 类型不兼容跳过 | 146 次（byte-compat 门正常工作） |
| 窗口视角 | cycle=1: `rank_loads=['10906','9829']` —— ring 累计首窗口双 rank 均衡 |
| 触发密度 | 46 周期 / ~1000 个 heat 窗口 ≈ 4.6%（失衡门限 w_lo/w_hi + K=8 正常过滤） |

每个迁移周期包含：规划（类型感知 planner）→ swap 暂存 → P2P 传输 → decode 流上分步 install（每步 1 层）。3802 次搬运的 install 拷贝全部计入 +2.1% 的 TPOT 开销内。

---

## 4. 逐阶段设备算子对比

### 每步平均（μs/步，dequeue 事件，dp0）

| 阶段（原始算子） | off | dyn_opt | **Δ** |
| --- | --- | --- | --- |
| main:graph_copy（aclnnInplaceCopy） | 301.7 | 312.5 | **+10.8** |
| main:h2d（acl_memcpy_h2d） | 165.5 | 171.0 | +5.5 |
| FillScalar（框架 fill + EPLB 窗口快照） | 147.9 | 153.4 | +5.5 |
| main:route_index（aclnnIndex） | 39.6 | 42.3 | +2.7 |
| main:moe_compute（MixedQuant） | 39.9 | 41.8 | +1.9 |
| main:stream_sync（record_event） | 34.7 | 37.2 | +2.5 |
| Gather（indexer + log2phy） | 35.6 | 36.1 | +0.5 |
| Sub/Cat/Cumsum 链 | 27.3 | 28.7 | +1.4 |
| Remainder（indexer + 差分） | 23.7 | 24.4 | +0.7 |
| D2H（memcpy_d2h） | 19.7 | 21.6 | +1.9 |
| InplaceZero（框架 + 计数清零） | 18.2 | 19.7 | +1.5 |
| InplaceAdd（acc_add） | 0.5 | 0.5 | 0 |
| `_record_expert_tokens_kernel`（融合核，仅 eager 可见） | 0 | 0.3 | +0.3 |
| **设备合计（上列阶段）** | **≈854** | **≈890** | **+35（+4.1%）** |

注：单阶段合计约占步长 6%（854μs / 14.2ms）——batch 8 下 decode 流设备占用率本就很低，与 1127 报告"decode 流 1.2% 设备占用"量级一致。

---

## 5. TPOT 增量归因

| 来源 | 增量 | 占 +300μs 比例 |
| --- | --- | --- |
| 可见设备算子（§4 差值合计） | +35 μs/步 | 11.7% |
| 非设备（流水线/调度/图内不可见部分） | +265 μs/步 | **88.3%** |

非设备部分的构成（与 1127 §4 同型，但绝对量被大幅压缩）：

1. **图内插入点的流水线打断**：每步 12 层 ×（1 融合核 + log2phy gather）≈ 12~24 个插入点——相比 legacy 形态的 12 层 × 3~4 个 python 算子（36~48 个/步；全量 43 层为 129~172 个/步）已坍缩一个量级；
2. **迁移 install 的 decode 流占用**：3802 次 moves 的 P1 install 拷贝在图回放间隙分步提交（graph_copy +10.8μs/步 即其主要体现）；
3. 步尾窗口边界操作（每 12 步一次快照+清零，ring_fill/zero 差值 +7.0μs/步 含框架自身增量）。

**对照 1127 的归因结构**（legacy，43 层 EP4）：TPOT +1400μs 中设备 7.4% / 非设备 92.6%。本次 +300μs 中设备 11.7% / 非设备 88.3%——结构相似，绝对量按层数与插入点数同步缩小。

---

## 6. 与 1125 全量 legacy 形态对比

| 维度 | 1125 legacy（`eplb_pd8_eplb_1125`） | 1128 优化后（本次） |
| --- | --- | --- |
| 模型/层 | 全量 43 层 identity | L12 减层 identity |
| 并行 | PD 分离 8 卡，D 侧 DP4×EP4 | 单机双卡 DP2×EP2 |
| 服务侧并发 | 8 seqs（D 侧 DP4 每 rank ≈ 2） | 8 seqs（DP2 每 rank ≈ 4） |
| 记账形态 | v4 per_step（每步 stack+zero+D2H） | ring 累计 + 融合核 |
| 图内插入点/步 | 129~172 | 12~24 |
| TPOT 增量 | +1400 μs（+4.8%） | **+300 μs（+2.1%）** |
| 输出长度形态 | 自然 EOS（45~512） | 全打满 512 |
| 停顿形态 | 未单测（v2 时代为突发型） | 均匀型（p99 差 0.1ms） |
| 稳定性 | uniform 组曾 wedge（morning） | 46 周期零失败 |

两批口径不同（层数/EP/PD/长度形态），**绝对值不可直接对表**；可比的是：每层归一后 legacy ≈ 32.6 μs/层/步 vs 优化后 ≈ 25 μs/层/步——且优化后数字中还包含真实搬运的 install 开销与"输出全 512"的长 decode 尾部。真正的同层同型 A/B（dyn_legacy 对照组）因 wedge 无法建立，见 §7。

---

## 7. legacy per_step 路径 wedge 发现

采集 dyn_legacy 对照组（`MP_EPLB_FLUSH=per_step + FUSED=0`）时**两次确定性复现**引擎挂起，现场存 `dyn_legacy_wedge_attempt1/`（完整 serve.log + 证据）：

```
cycle=0 planned: rank_loads=['621251', '0']   ← 首窗口只含第 1 步瞬时计数, rank1 视角为 0
                                                    (expected_cost 失衡 10.7×)
→ 双 rank 规划发散 → 同一 swap 被重复暂存
ERROR [mp-eplb] install mismatch: layer=5 proj=w13 kind=swap arriving=221 slot=106
       slot_size=4194304 staged=8388608        ← staged 恰为槽位 2 倍
→ install 校验丢弃 commit → 传输状态悬挂 → 引擎挂起(shm_broadcast 60s 无消费)
```

**ring 累计模式天然免疫**：首窗口含 12 步累计计数，双 rank 视角均衡（`['645179','630879']`），22+ 周期零 mismatch。这一发现直接推动了开关与 legacy 路径的删除（`9daa25c9f` 删 FLUSH/FUSED 开关，`ebac8e724` 删 plan-only——dynamic 即规划+真实搬运唯一形态）。

---

## 8. 结论与后续

### 结论

1. **优化后混精 EPLB（含 3802 次真实搬运）TPOT 开销 +2.1%（14.2→14.5ms），TTFT 零影响，无突发停顿**；
2. 设备算子增量仅 +35 μs/步（+4.1%），其余为图内插入点的流水线影响——插入点数已从 129~172/步（43 层 legacy）坍缩至 12~24/步（12 层优化后）；
3. legacy per_step 路径在 EP2 下确定性 wedge（首窗口瞬时计数 → 规划发散 → 重复暂存），ring 累计模式免疫——已随开关删除一并移除；
4. 方法论沉淀：off 组交叉校准 + 组间差值口径（绝对计数混入框架算子）；图内算子不产生 dequeue 事件，融合核仅 eager 路径可见（204 次）。

### 后续

- **全量 43 层复测**：双卡减层数字外推需谨慎，待 8 卡空闲后在全量模型上以当前唯一形态重标定（对应 `docs/eplb/mixed_precision_eplb_implementation.md` §12 的待重标定项）；
- **层次 3（expert_map 剩余 ~4μs/层 + gather 插入点）**：唯一剩余的图内插入点是 log2phy gather，接基线 `update_expert_map` 机制可再消一层；
- 路由链 #5 / 空槽语义 #3 接线后，迁移期间的输出正确性门禁方可解除（bring-up 警告仍在）。

---

*产物索引：`output/d2_ab_levels_1128/{off,dyn_opt}/`（metrics.txt、press_prof.log、mp_eplb_cycles.log、profiling/dp0*/ASCEND_PROFILER_OUTPUT/trace_view.json）；`dyn_legacy_wedge_attempt1/`（wedge 现场）；解析脚本 `tools/eplb/eval/analyze_d2_ab_traces.py`；原始解析输出 `trace_analysis.txt`。*
