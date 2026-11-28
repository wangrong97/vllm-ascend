# 夜间实验计划 — night_mod_1128（2026-11-29 00:00 自动执行）

> 编排：`tools/eplb/night1128/night_mod_1128.sh`（定时器 `launch_at_midnight.sh`，断点续跑安全）
> 输出根目录：`output/night_mod_1128/`
> 关联代码状态：路径 B（冗余复制容量链）7/8 墙已拆（最新 `8db3e84e6`）；本夜实验1/2 使用 swap-only（R=0），不依赖路径 B

---

## 0. 总执行序与时间预算

| 序 | 阶段 | 时长（最坏） | 产出 |
| --- | --- | --- | --- |
| R | **冗余专家搬运 bring-up（最优先，上限 10 试）** | 每试 ~17min | `.replica_success` + 四门禁证据 |
| 0 | GSM8K 试跑 + 数据集决策 | 10~25min | `.dataset_decided` + 失衡实测 |
| 1 | 并发扫描实验 | ~3.4h | 6 点 × 2 组 × 2 rep |
| 2 | 规划周期扫描实验 | ~2.5h | 7 点 × 2 组 × 2 rep |
| — | 晨间汇总绘图 | 自动 | 曲线 PNG + `SUMMARY.md` |

合计最坏 ~9h（R 一次通过则 ~8h），最晚次日 ~09:00 完成。

---

## 阶段 R：冗余专家搬运 bring-up（用户指定最优先）

**目标**：真机首次完整走通冗余专家复制——对话正确、fill 搬运真实执行、token 分流真实激活。

**配置**：PD8、identity 全量模型、`EPLB_OPTIONS={"K":8,"R_vq2":16,"R_mx4":8,...}`（EP4 → 每 rank 2+1 类型化 spare 尾槽，物理空间 280）。

**每试流程与四道门禁**（最多 4 试，任一失败归档续试）：

| 门禁 | 判据（取自 serve 日志 / 客户端） |
| --- | --- |
| ① 迁移前对话正确 | `verify_conv` FINAL 8/8 |
| ② fill 搬运真实执行 | 300 题压测驱动后 `migrate: layer=…applied=[1-9]` ≥1 条 |
| ③ token 分流真实激活 | `[mp-eplb] replica rotation active` ≥1 条（`_rebuild_routing_remap` 发现多槽专家 → log2phy 轮转表生效的直接证据） |
| ④ 迁移活跃期对话正确 | 压测后再次 `verify_conv` 8/8（副本在服务） |

全过 → `.replica_success`（断点续跑跳过）；上限 10 试循环；全过 → `.replica_success` 且实验1/2 各增 **rep 组**（R=16/8 冗余搬运，同一扫描点三组对照）；10 试未过 → 转入既定实验（rep 组跳过）。

**背景**：此前 8 次尝试逐墙推进（bank 类型化哨兵 → moe_config 容量 → placement 放行 → 内核 expert_num → 容量分块物理 id → 占位元数据唯一性），第 7 墙（43/43 层 validity 失败，spare 占位 id 重复破坏路由元数据严格递增）已修（`2bff14333`），本阶段即其真机验证。

---

## 步骤 0：GSM8K 试跑与数据集决策

**目的**：确认 plan 与热点专家交换在 GSM8K 真实负载下是否自然生效（默认 `tau_slow=0.05`，有真实失衡才搬运——不人为压低阈值）。

```
**前置跳过条件**：若阶段 R replica 已通过（`.replica_success` 存在），冗余搬运已真实生效——无需构造虚拟数据集，直接沿用 GSM8K。

试跑 dyn(b32, 400 题) → 日志判定:
  planned(moves≥1) ≥1 且 applied ≥1
  ├─ 两者都过 → 交换真实生效 → 全程 GSM8K 原集
  └─ 任一为 0 → 虚拟数据集构造(经验法):
       分块实测 rank 偏向(EPLB 自身周期日志) → 贪心组合(允许重复)逼近 1.9×
       → 全长验证 → 达成 ≥1.15 采用 / 否则回退原集(如实记录)
```

rank 失衡比例同时记录（仅参考）。**off 与 dyn 全程同数据集**（配对可比）。

**1.9× 的可行性结论**（已分析）：解析构造不可行——hash 层 token 引导上限 ~1.07×（仅 3/43 层可控）、GSM8K 总体本身 1.03× 均衡；基线 `expert_map_path` 式倾斜初始放置语义最正确但需 bootstrap 搬运 + #5 路由接线（后续方案）。经验法是当前唯一可自动化的真实构造，达成值以实测为准。

---

## 实验 1：vllm 服务侧并发扫描

| 维度 | 取值 |
| --- | --- |
| 服务侧并发（batch） | 8 / 16 / 24 / 32 / 48 / 64 |
| 分组 | `off`（EPLB 关闭）vs `dyn`（混精 EPLB 热点专家**交换**，swap-only R=0，默认 tau_slow） |
| 重复 | 每点 2 遍（同一 serve 连续两轮，防波动） |
| 服务形态 | PD8 分离（P 0-3 eager / D 4-7 graph B64，DP4×EP4，proxy 8000） |

## 实验 2：规划周期扫描（batch 固定 32）

| 维度 | 取值 |
| --- | --- |
| heat_steps（规划/热度窗口步数） | 100 / 500 / 1000 / 1500 / 2000 / 2500 / 3000 |
| 其余 | 同实验 1（含 2 rep；off 组不随 heat 变化，作同会话基线） |

新增 `EPLB_OPTIONS.heat_steps`（0=legacy 自动 `min(64, layers)`=43；>64 需显式值）驱动，窗口越长周期越长、单周期负载视图越平滑。

---

## 压测口径（两实验共用）

| 项 | 值 | 说明 |
| --- | --- | --- |
| 数据 | **GSM8K test 全量 1319 题** | 内容多样性保路由多样性 |
| 输入长度 | **自然**（原题文本直发） | 应要求取消定长 |
| 输出长度 | **自然 EOS**（max_tokens=512 仅上限） | 同上 |
| 采样 | temperature=0 | 确定性 |
| 并发语义 | 客户端 in-flight = 服务侧运行 seqs = batch 值 | `fixedlen_gsm8k_client.py --concurrency` |
| 计时 | SSE chunk 时间戳；TPOT 用 `usage.completion_tokens`（不数 chunk，防 transport 合并） | 与既有口径一致 |
| profiling | **不采集** | 功能/性能数字为主 |
| 搬运确认 | 每组 `migration_gate.txt`（planned/applied 行数） | SUMMARY 逐组标注 |

可比性依赖**同数据集 + 2-rep 协议**（rep 间 min-max 带反映系统噪声），与 1125 方法论一致。

---

## 晨间产物

| 产物 | 内容 |
| --- | --- |
| `exp1_batch_tpot.png` / `exp1_batch_thru.png` | TPOT、吞吐 vs batch 各一张（off/dyn/rep，2-rep 均值 ± 波动带） |
| `exp2_heat_tpot.png` / `exp2_heat_thru.png` | TPOT、吞吐 vs heat_steps 各一张（batch=32） |
| `SUMMARY.md` | 全部 26 组 TPOT/吞吐/搬运确认表 + 阶段R 结果 + 数据集决策记录 |
| `supervisor.log` | 全程时间线（每组的 READY/rep/migration 判定） |
| `replica/attemptN/` | 阶段R 现场（pd.log、verify_pre/post、drive 指标、mp_eplb_cycles） |
| 每组目录 | `pd.log`、`rep{1,2}_summary.json`、`rep{1,2}_reqs.jsonl`、`press.log` |

## 故障处理与续跑

- 组级 `.done` 跳过、`.failed` 留样重跑；阶段R `.replica_success`、步骤0 `.dataset_decided` 同理
- 每组起服前清场 + HBM 回落守门（≤6.5GB）；压测期检测引擎 wedge 签名（`No available shared memory broadcast`）即标记失败留样
- 起服失败 40×20s 超时留样续跑

## 关键提交链（截至计划定稿）

```
8db3e84e6 阶段R 门禁 + 分流可观测日志
2bff14333 第6/7墙修复(全局spare数 + 合成唯一占位id)
c0dca3377 步骤0判据=plan/交换真实生效
38ffd93f2 自然长度(取消定长)
128dac5d5 虚拟数据集构造(经验法)
a7978f271 默认tau_slow(真实失衡才搬运)
c084f67f9 全量1319题
54adc19b3 夜间工具链 + heat_steps选项
f30deb622 容量分块物理空间
(路径B更早: 835ab1261 / fee158a53 / 3b72c7b77)
```
