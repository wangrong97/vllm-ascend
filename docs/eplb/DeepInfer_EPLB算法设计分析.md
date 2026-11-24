# DeepInfer EPLB 算法设计分析(对照 mp-eplb)

> 源码:`/mnt/share/w00608002/work/eplb/DeepInfer/`(DeepSeek 生产推理框架开源版,offline inference 形态)
> 核心文件:`deepinfer/model_executor/eplb/{__init__.py, policy.py, shuffle.py}`(共 ~790 行)+ 模型接线 + 测试
> 阅读目的:为 mp-eplb 生产化(§11 #1 真实迁移、§9.7 降频 flush 路线)找参考实现;本文所有行号对应该 checkout。

---

## 目录

1. [模块与接线](#1-模块与接线)
2. [整体流程图解](#2-整体流程图解)
3. [记账设计:计数零 python 成本](#3-记账设计计数零-python-成本)
4. [放置算法(两阶段,全向量化)](#4-放置算法两阶段全向量化)
5. [权重搬运(shuffle)](#5-权重搬运shuffle)
6. [调度节奏与生产配置](#6-调度节奏与生产配置)
7. [与 mp-eplb 逐项对照](#7-与-mp-eplb-逐项对照)
8. [可落地借鉴清单](#8-可落地借鉴清单)

---

## 1. 模块与接线

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `eplb/__init__.py` | 434 | `ExpertLoadBalancer`(计数窗口/重排调度/指标)+ `ExpertLoadBalancerManager`(多层分组) |
| `eplb/policy.py` | 140 | `rebalance_experts_global`:冗余副本分配 + rank 放置,纯 torch 向量化 |
| `eplb/shuffle.py` | 218 | 权重 inplace 搬运:跨机 NCCL batched P2P / 单机 symm_mem IPC 镜像 |

接线三处:

- **初始化按同构 layout 分组**(`models/deepseek.py:324-364`):expert 数/权重形状/dtype/EP 组相同的 MoE 层共享一个 `ExpertLoadBalancer`,窗口与 all_reduce 状态合并;`ExpertLoadBalancerManager` 维护全局层号 → (balancer, 本地层号) 索引,对上层暴露逐层状态 `ExpertLoadBalancerLayerState(logical_to_physical_map, logical_count, expert_count)`(NamedTuple)。
- **每步钩子挂在采样之后**(`deepseek.py:402-404`):`sample()` 尾部 `expert_lb.step(is_prompt)`,不进 forward 关键路径;LB 比值经 `sampler_output.post_funcs` 延迟取出(避免同步)。
- **路由直接消费映射**(`models/v4_modules/mlp.py:392-393`):topk gate 传 `to_physical_map=logical_to_physical_map, logical_count`——逻辑→物理映射(含副本选择)在打分阶段生效,dispatch/combine 侧无感知。

术语(`moe.py:3-8` 文件头):logical = 模型定义的 n_routed_experts;extra = 冗余副本数;physical = logical+extra(参数行数,须被 ep_size 整除);local = physical/ep_size。**冗余副本直接在 parameter shape 里**(初始布局 = `[routed experts, 复制的热点 experts]`,`get_initial_global_physical_to_logical_map`,`__init__.py:31-39`)。

## 2. 整体流程图解

### 2.1 三条时间尺度总览

```
时间轴 ───────────────────────────────────────────────────────────────▶

【每 1 步】forward + sample 之后(全部是异步 device op,无 python 循环、无 D2H)
  gate 查 logical_to_physical_map 选物理槽位 → DeepEP dispatch 发 token
  dispatch 顺手:expert_count[layer][local_expert] += 收到的 token 数
  sample 尾部 expert_lb.step(is_prompt):
      ① window[i] ← expert_count          (写入环形窗口第 i 槽,i=(i+1)%100)
      ② expert_count.zero_()              (供下一步重新累加)
      ③ 重排计数 +1 ── 未到期 ──▶ 到此结束 ★稳态每步开销仅此三连

【每 128 步】负载比统计(独立节奏,仅日志用)
  all_gather 各 rank token 数 → moe_load_balance_ratio(non_blocking 异步取)

【每 N 步】★重排时刻(N=1000 prefill / 10000 decode;首次提前到 N/4)
  _rearrange_experts():
      窗口聚合(scatter_add_ + all_reduce,一次集合通信)
   → rebalance_experts_global(两阶段放置算法,见 2.3)
   → shuffle 权重 inplace 搬运(P2P / IPC 镜像,见 2.4)
   → 三张映射表就地更新 → 下一步 gate 即按新布局路由
```

### 2.2 每 step 的数据流(单层视角)

```
hidden_states
   │
   ▼
┌─────────────────────────────────────────────────────────────────┐
│ TopKGate(mlp.py:392)                                            │
│  打分 → topk 选出 k 个 logical expert                            │
│  ★查 logical_to_physical_map[layer][logical]                   │
│    = [phy_0, phy_1, ...]  该 expert 的全部副本槽位(-1 无效)      │
│  ★logical_count 传入 gate,副本选择/权重分配在打分阶段完成        │
│  输出 topk_idx = 物理槽位号(0..num_physical-1)                   │
└─────────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────────┐
│ DeepEP dispatch(mlp.py:474)                                     │
│  按物理槽位 all-to-all 把 token 发给持有该槽位的 rank             │
│  ★cumulative_local_expert_recv_stats = expert_count            │
│    每 rank 实际收到的 token 数由通信库直接累加进 device tensor    │
│    ←── 记账零成本的关键:不包装 forward、无额外算子                │
└─────────────────────────────────────────────────────────────────┘
   │
   ▼
   expert 前向计算 → combine(结果发回原 rank) → ... → sample
   │
   ▼ (整步结束)
┌─────────────────────────────────────────────────────────────────┐
│ expert_lb.step(is_prompt)(deepseek.py:404,采样之后)              │
│  ① window[i].copy_(expert_count)   环形槽位滚动                  │
│  ② expert_count.zero_()            异步,下步 dispatch 继续累加   │
│  ③ 到期判断:未到 N 步 → 返回(零同步、零通信)                      │
└─────────────────────────────────────────────────────────────────┘
```

### 2.3 重排时刻:聚合 → 两阶段算法 → 搬运 → 换表

```
step 计数到达 N(首排 N/4)
   │
   ▼
① 聚合(__init__.py:235-254,整个周期仅此一次集合通信)
   window [100 步, 43 层, local_phy]
      │ scatter_add_ 按 physical_to_logical_map
      ▼ 把本地槽位负载归并到 logical 维
   [100, 43, num_logical](本 rank 视角)
      │ EP all_reduce(各 rank 的 logical 负载求和)
      ▼
   logical_expert_token_counts [100, 43, num_logical]  ★仍在 device
   │
   ▼
② 放置算法 rebalance_experts_global(policy.py,全 torch 向量化)
   │
   ├─ 阶段一:给热点 expert 发冗余副本(逐层独立,共 num_redundant 轮)
   │    每轮对每个候选 j 计算:
   │      给 j 加 1 个副本后,本层本步的"每副本负载"变为
   │      max( 其余 expert 的 load_e/count_e , load_j/(count_j+1) )
   │    选使 Σ_{窗口 100 步} 上式最小的 j(向量化 argmin,1e-4 扰动保确定性)
   │    登记新槽位 physical_to_logical[num_logical+i] = j
   │
   └─ 阶段二:_batch_greedy_indices 把全部副本铺到各 rank(逐层独立)
        目标:min Σ_{窗口步} max_{rank}(该 rank 的负载)   ← 峰值最小化
        副本按负载降序(stable sort 保持原槽位序)逐个放置:
            尝试放 rank j 后的 score = Σ_step max(loads[j]+v, peaks)
            argmin 选 rank(同分取最小 rank ID,确定性);满员屏蔽
        循环体是 batched torch op:43 层在同一循环中并行推进
        ⇒ 新 physical_to_logical_map(每层 = 原槽位的一个排列)
   │
   ▼
③ 搬运 shuffle(旧 map, 各层权重, 新 map)  ← inplace,详见 2.4
   │
   ▼
④ 换表:physical_to_logical / logical_to_physical / logical_count
        .copy_(新表) → 不改 dispatch 代码,下一步 gate 自动按新布局路由
```

### 2.4 shuffle 权重搬运(单层示例,3 expert/rank × 2 rank)

```
旧布局 origin                新布局 current          (格=物理槽位,数=logical)
rank0 [ 3 | 1 | 7 ]          rank0 [ 3 | 5 | 7 ]
rank1 [ 5 | 2 | 9 ]          rank1 [ 1 | 2 | 9 ]

第一步 卡内直拷(_plan_intra_copies):origin∩current 且本卡有的
   rank0: slot0 (3→3)、slot2 (7→7)  免通信
   rank1: slot1 (2→2)、slot2 (9→9)  免通信

第二步 跨卡搬运:本卡没有的 expert(_remote_routes 找收发双方)
   rank0 缺 5 ──▶ rank1 slot0 持有 ── P2P 收/镜像读
   rank1 缺 1 ──▶ rank0 slot1 持有 ── P2P 收/镜像读

   多副本配对(1 个 expert 有 s 个 sender、r 个 receiver,n = r // s):
     _paired_sender(j) = j // n          (j < n*s:前段均分,每个 sender 供连续 n 个)
                         j − n*s         (尾段轮转补齐)
     ★收发两端调用同一公式 → isend/irecv 配对必然一致

   通用路径:op 按 (本rank − 对端rank) mod P2P_GROUPS 分桶
             逐桶 batch_isend_irecv + wait(攒批降争用)
   单机路径:symm_mem IPC 镜像(仅一层大小,逐层刷新)
             barrier → mirror←本卡权重 → barrier → 直接 copy_ 读对端 mirror
             ⚠ NPU 不支持 symm_mem(__init__.py:199),只能走 P2P 路径
```

---

## 3. 记账设计:计数零 python 成本

这是与我们差异最大的一层。`mlp.py:474,555`:

```python
cumulative_local_expert_recv_stats=self._eplb_layer().expert_count
```

`expert_count [num_moe_layers, num_local_physical]`(int,device)被直接传给 DeepEP dispatch——**通信库在分发时顺手把本 rank 实际收到的各 expert token 数累加进该 tensor**,不需要包装 forward、没有每步 stack/D2H。

每步 `step()`(`__init__.py:131-138`)只做三件事,全是异步 device op:

1. `expert_count` 环形写入 `_expert_count_window [window_size=100, layers, local_physical]`(`copy_`);
2. 重排计数 + 到期触发 `_rearrange_experts()`;
3. `expert_count.zero_()`(供下一步累加)。

**窗口全程驻留 device**,只在到期 rearrange 时才落统计(`__init__.py:235-254`):本地 physical 槽位按 `physical_to_logical_map` `scatter_add_` 聚到 logical 维,再一次 EP `all_reduce`——每 rearrangement 周期仅此一次集合通信。

负载比统计(供日志的 moe_lb)独立节奏:每 `DEEPINFER_MOE_LB_STAT_INTERVAL=128` 步一次 `all_gather_into_tensor`,结果 `to("cpu", non_blocking=True)` 挂 pending,采样 post_func 里才 `.item()`(`__init__.py:167-193`)——统计链路完全异步。

## 4. 放置算法(两阶段,全向量化)

`policy.py` 的 `rebalance_experts_global(tokens_per_expert [num_steps, layers, num_logical], num_physical, num_local)`:

### 阶段一:冗余副本分配(`policy.py:99-123`)

`num_redundant` 轮贪心,**逐层独立**,每层每轮选一个 logical expert 复制,判据:

> 给 expert j 加一个副本后,使该层 `Σ_{窗口 steps} max_e(load_e / count_e)` 最小
> (即最小化加副本后、窗口内各步的最大每副本负载之和;对非 argmax 的 j 该值不变,对 argmax 的 j 为替换后重算值)

向量化实现:算当前每副本负载 `score = tokens/(count)`,取每层 argmax 位置,只把该位置替换成 `tokens/(count+1)` 再取 max——得到"副本给 j"时的最大每副本负载,`sum(0).argmin` 选 j(sum 对窗口步维求和,得到逐层决策)。两个确定性设计:

- `tokens + arange*1e-4` 扰动(`policy.py:109`)保证 argmax 唯一(注释明确 NOTE);
- `logical_count` 副本表随轮更新,`logical_to_physical_map` 同步登记新槽位。

### 阶段二:rank 放置(`_batch_greedy_indices`,`policy.py:12-70`)

目标函数显式写成(**逐层独立**,`policy.py:43-44` 注释原文):

> min `Σ_{step i} max_{rank j} (Σ_{e∈j} load_e,i)`——**最小化窗口内各历史步的峰值 rank 负载之和**(比最小化均值更贴合同步瓶颈:最慢 rank 决定步时延)

贪心:physical 副本按每副本历史总负载降序(`argsort(descending=True, stable=True)` 保持原槽位序),逐个 expert 尝试放入各 rank——`candidates = max(loads_j + v, peaks)` 对所有窗口步取峰值再求和得 score;排除已满 rank 后 `argmin`,**同分取最小 rank ID**(确定性)。循环体是 batched torch op:**所有层在同一循环里并行处理**,共 `num_physical` 次迭代,无 per-expert python 循环。

`num_local == 1` 时跳过阶段二(EP 数 = physical 数,放置唯一)。

测试(`tests/models/test_eplb_policy.py`)覆盖:结构自洽(phy2log/log2phy 互逆、副本总数守恒)、确定性(同输入两次运行 bit 级一致)、边界分布(uniform/单热点/全零)、`_batch_greedy` 目标函数与并列打破——用例设计可直接搬到 `tests/eplb_mp/`。

## 5. 权重搬运(shuffle)

输入新旧 `physical_to_logical_map` + 各层权重,**inplace** 改写,只额外占一层接收缓冲。

### 通用路径:`expert_model_parallel_shuffle_inplace`(`shuffle.py:65-147`)

- 先规划卡内拷贝 `_plan_intra_copies`(origin 与 current 交集,槽位不冲突的直接 `buf[dst].copy_(weight[src])`);
- 跨卡部分按 expert 粒度算收发双方 `_remote_routes`(senders=持有者首槽位,receivers=需要且本卡没有的 rank);多副本供给用 `_paired_sender` 均分+轮转配对,**收发两端调用同一函数**,保证 P2P 两端一致(`shuffle.py:47-53`);
- op 按 `(本rank − 对端rank) mod DEEPINFER_REARRANGE_P2P_GROUPS` 分桶,逐桶 `batch_isend_irecv` + `wait`——分桶降低瞬时 P2P 争用;
- 收尾把缓冲落回权重槽位(同 expert 多槽位只收一次,其余从首槽位本地复制)。

### 单机路径:`..._intranode`(`shuffle.py:150-218`)

- 首次 rearrange 时 `symm_mem.empty + rendezvous` 建一层权重的 IPC 镜像(`__init__.py:195-220`,先 `empty_cache` 防 OOM);
- 逐层刷新:双 barrier 分隔"镜像写入"与"读对端",每 rank 从对端镜像直接 `copy_`,零通信库调用;
- 镜像只容纳一层 → 显存开销一层权重,与层数无关。

⚠ NPU 现状:`__init__.py:199` 标注 `TODO(NPU): NPU doesn't support symm_mem yet`——Ascend 上只能走通用 P2P 路径(对应我们的 HCCL backend)。

## 6. 调度节奏与生产配置

环境变量(`deepinfer/environ.py:118-128`)与部署文档(`doc/inference_deployment_qa.md:121-131`):

| 参数 | prefill | decode |
| --- | --- | --- |
| 冗余专家/卡 | 4 起步(取整到 ep_size 整除) | 1 起步(EP64 下含共享专家外 7 expert/卡) |
| 统计窗口 `EXPERT_COUNT_WINDOW_SIZE` | 100 步 | 1000 步 |
| 重排间隔 `REARRANGEMENT_STEP_INTERVAL` | 1000 步 | 10000 步 |
| 实测 moe_lb(最慢 rank/均值) | **1.074**(EP4DP4)/ 1.045(EP2DP2) | **1.090**(EP64) |

调度细节(`__init__.py:102-165`):

- 首次重排提前到 1/4 间隔(`:121-123`),尽早纠正冷启动不均衡;
- 窗口大小必须 ≤ 重排间隔(校验 `:106-111`);
- prefill 特殊处理:normal engine 默认 prompt 步不推进重排计数(`_skip_rearrangement_on_prefill`),可选 `REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE` 让 prefill 后下一步立即重排;
- 重排在 rank0 计时并输出 rank_balance / logical_balance / physical_peak / 耗时(`:290-325`),`SHOW_EPLB_DETAIL` 可打逐层负载表;
- 同步点显式标注 `@allow_cuda_sync()`(框架有 cuda-sync guard 测试防止隐藏同步)。

## 7. 与 mp-eplb 逐项对照

| 维度 | DeepInfer EPLB | mp-eplb(本仓) | 备注 |
| --- | --- | --- | --- |
| 计数来源 | DeepEP dispatch 原生写 `expert_count`(`mlp.py:474`) | `counted_apply` 包装 apply,随 decode 图捕获回放 | 他们零额外算子;我们每步 3-4 个 device op/层 |
| 每步 flush | 无(窗口驻留 device,`copy_`+`zero_` 异步) | v2 同步 `.cpu()`;v4 异步但仍每步 stack+zero 提交 | 我们残余 ~5.8ms/步的根因 |
| 统计上 CPU 时机 | 仅 rearrange 边界一次 all_reduce;LB 比值 non_blocking pending | v2/v4 每步 D2H(异步) | §9.7"降频 flush ÷43"的完全体 |
| planner | batched torch 向量化,目标 = min Σ_step peak_rank_load | python 43×256 循环,~5ms/cycle | 可直接参考其向量化结构 |
| 权重迁移 | 生产化:inplace P2P 分桶 / IPC 镜像两条路径 | plan_only(§11 #1,未执行) | 迁移协议可参考 |
| 混精感知 | **无**(权重同构,cost=token 数) | 有(1.9× 字节比、w13/w2 分型 cost table) | 我们的差异化 |
| 冗余副本位置 | physical 槽位在 parameter shape 内 | GS32 bank 形态;spare 已移除(§11 #3,内核 count=0 输出 NaN) | 约束不同:他们无 bank/resident 语义 |
| 引擎形态 | 单引擎,prefill/decode 共用(is_prompt 区分) | PD 分离,仅 D 侧注入 | 他们无 P/D 拓态问题 |
| 确定性 | stable sort + argmin 同分最小 ID + 1e-4 扰动 | SplitTable 确定性 + EWMA 不进选择 | 思路一致,实现可互相印证 |

## 8. 可落地借鉴清单

对应本仓 TODO(编号见 `mixed_precision_eplb_implementation.md` §11):

1. **计数驻留 device + 窗口边界才同步**(消 §9 残余 5.8ms/步):
   - 短期 ✅ **已实施(2026-11-23)**:`_patch_load_accounting` 改持共享计数器行视图(单个 `[43 层, 本地专家]` 常驻张量),每步主 stream 仅 2 个异步 op(环形窗口写入 + 计数清零,与 DeepInfer `step()` 同构),D2H 仅在 heat 窗口边界发生(双窗口缓冲防竞争,在途未完丢弃该窗口并告警);边界后后台线程逐行重放 43 个 `record_step`,launches/窗口语义与逐步形态等价(`tests/eplb_mp/...::TestDeviceResidentRing` 覆盖)。开关 `MP_EPLB_FLUSH=ring|per_step`,默认 ring;真机收益(86 op→2 op/步)待标定;
   - 长期:若 NPU dispatch 算子(`npu_moe_distribute_dispatch_v2`,§11 #7)能输出 per-expert recv 计数,则连 counted_apply 都可去掉。
2. **planner 向量化**(§11 #1 前置):按 `_batch_greedy_indices` 的 batched 结构重写 `planner.py` 的 rank 放置;目标函数从"最小化均值"改"最小化 Σ_step peak_rank_load"更贴同步瓶颈;`test_eplb_policy.py` 的结构自洽/确定性/并列打破用例模式搬入 `tests/eplb_mp/`。
3. **真实迁移参考**(§11 #1/#2/#3):P2P 收发配对协议(同一函数两端一致)、`(rank 差 mod N)` 分桶、一层镜像逐层刷新的显存控制;NPU 无 symm_mem,走 HCCL P2P 对应通用路径——`MPRuntime` 的 staging 设计可对照简化。
4. **不必照搬**:混精 cost table(我们的核心差异)、bank/resident 语义(约束不同)、单引擎 prefill 策略(PD 分离下不适用)。

---

**一句话总结**:DeepInfer 把 EPLB 做成"计数零成本(通信库代写)→ 窗口驻留 device → 边界一次 all_reduce → 向量化 planner → inplace shuffle"的五段流水,每步稳态开销仅两次异步 device op;这正是 mp-eplb §9.7 生产化路线的已验证形态,其中计数驻留 device 与 planner 向量化两处可直接移植,而混精感知仍是我们的差异化能力。
