# EPLB 代码阅读指南

> 本仓存在**两套 EPLB 实现**:`mp-eplb`(混精版,本项目的工作)与**基线版**(vllm-ascend 原生 + 上游 vLLM 骨架)。
> 本文给出两套的入口、推荐阅读顺序与语义锚点;流程/边界/修复台账见《mixed_precision_eplb_implementation.md》(下称"实现文档")。

---

## 目录

1. [两套实现一览](#1-两套实现一览)
2. [路线 A:mp-eplb 混精版](#2-路线-amp-eplb-混精版)
3. [路线 B:基线版(原生 vllm-ascend EPLB)](#3-路线-b基线版原生-vllm-ascend-eplb)
4. [建议路线与语义锚点](#4-建议路线与语义锚点)

---

## 1. 两套实现一览

| | mp-eplb(混精版) | 基线版 |
| --- | --- | --- |
| 定位 | 混精感知的专家负载均衡(vq2/mxfp4 混型权重) | 全专家同构的原生 EPLB |
| runner | v2(`VLLM_USE_V2_MODEL_RUNNER=1`) | v1(`step_eplb_after` 装饰器) |
| 计数来源 | `counted_apply` 包装 apply + group_list 差分 | MRV2 算子直出 `expert_tokens` + 设备开关 |
| 规划 | TCSB + ReplicaAllocator(混精 cost table) | python policy(stair/hierarchical) |
| 权重搬运 | MigrationExecutor(分代 staging + decode 流 drain + 字节兼容门) | EplbUpdator(P2P 分 iteration) |
| 文档 | 实现文档 §5(六条链)/§11(边界)/§12(修复台账) | — |

## 2. 路由 A:mp-eplb 混精版

主线索:驱动(1 个文件)+ 算法包(9 文件,2386 行)。**按序号顺序读**:

| # | 入口 | 内容 | 对应实现文档 |
| --- | --- | --- | --- |
| 1 | `vllm_ascend/worker/v2/eplb_mp_driver.py:523` `create_mp_eplb_driver()` | **总入口**:开关解析(MP_EPLB_MODE/PLAN_ONLY/UNSAFE/FLUSH/P2_SYNC)→ 共享计数器+双窗口 → MPRuntime → 真实迁移分支(位图 all_gather、layouts、compat 门、HCCL backend、log2phy 挂载) | §5.1 链① |
| 2 | 同文件 `:394` `_patch_load_accounting()` | 记账注入:层计数 = 共享张量行视图,图内 `add_` 地址恒定 | §5.2 链② |
| 3 | 同文件 `:260` `MpEplbDriver.flush()` | ring flush(每步 2 算子 + 边界双缓冲提交)+ drain 调用;`:44` `scatter_local_to_global` | §5.3/§5.3.1 链③ |
| 4 | 同文件 `:56` `_AsyncFlushWorker` | 后台线程:存活散射 → EP all_reduce → 整窗 D2H → 43 步喂慢环 | §5.4 链④ |
| 5 | `vllm_ascend/eplb/mp/controller.py`(`step`/`on_step_begin`/`_run_planning`) | 慢环状态机:HEAT 43 步 → planning(units 全层、MoveCarrier mirror 单点、禁配对)→ MIGRATE 逐 unit;迁移可观测计数 | §5.5 链⑤ |
| 6 | `vllm_ascend/eplb/mp/migrator.py` `MigrationExecutor` | `prepare_layer`(兼容门→staging entry→rank 对称 P2POp 携槽位)→ `issue` → `commit_layer`(wait + 延迟设备提交队列 + 失败回退) | §5.6 链⑥ |
| 7 | `vllm_ascend/eplb/mp/full_ffn_runtime.py` | `FullFFNBankLayout`(bank 位图字节几何)、`FullFFNBankSlicer/Staging`(分代池)、`HCCLCommBackend`(migration stream/事件握手)、`MPRuntime`(install/`_rebuild_routing_remap`) | 链⑥ 执行细节 |
| 8 | `vllm_ascend/eplb/mp/{placement,planner,cost_model,split_table,config}.py` | 放置镜像(单槽索引/槽位类型对/完整交换 swap)、TCSB/ReplicaAllocator、1.9× 字节比成本表、SplitTable、开关解析 | 算法层 |

**挂载点**:`vllm_ascend/worker/v2/model_runner.py:329`(driver 创建)、`:855`(每步 flush)。
**启动器**:`tools/eplb/serve/run_pd_w2a8_eager_graph.sh`(`EPLB_MODE/EPLB_MIGRATE/EPLB_MIGRATE_UNSAFE/EPLB_OPTIONS/PROF_DIR_*`);单机调试形态 `tools/eplb/serve/run_single_w2a8_eplb_debug.sh`(后四卡)。
**测试**:`tests/eplb_mp/`(74 用例;`test_mp_cycle.py` 为主战场:状态机/迁移延迟/install 端到端/位图-layout 字节对账/ring 等价性)。

## 3. 路由 B:基线版(原生 vllm-ascend EPLB)

| # | 入口 | 内容 |
| --- | --- | --- |
| 1 | `vllm_ascend/ops/fused_moe/routed_experts.py:333` `_record_v2_eplb_load()` | **计数源头**:MRV2 dispatch 算子直出 expert_tokens,经自定义 op 累加进常驻视图,`should_record_tensor` 设备开关自选通 |
| 2 | `vllm_ascend/worker/v2/eplb.py:37` `AscendEPLBController` | 采样相位控制(`prepare_forward`/`set_batch_phase`,只在选定相位记录) |
| 3 | `vllm_ascend/distributed/eplb/eplb_state.py:148` `AscendEplbState` | `:340 step()` 设备环窗推进 + 采样 mask;`:374 collect_global_load_stats()` 双 all_reduce(cpu_group 对齐 mask + device_group 聚合样本) |
| 4 | `vllm_ascend/eplb/eplb_updator.py:32` `EplbUpdator` | 权重搬运:`update_iteration` → P2P `batch_isend_irecv` 分轮推进 |
| 5 | 上游骨架 `site-packages/vllm/distributed/eplb/` | `async_worker.py`(守护线程+独立流+事件)、`eplb_state.py`(rearrange 语义)、`eplb_communicator.py`(pinned 通信)、`rebalance_execute.py` —— mp-eplb v4 异步 driver 的原型(实现文档 §9.5"上游正确姿势") |
| 6 | `site-packages/vllm/v1/worker/gpu/eplb_utils.py:21` `step_eplb_after` | v1 每步装饰器(model_runner import 的即此) |

### 3.1 记账算子 `ascend_eplb_record_expert_tokens` 详解(条目 1 展开)

**是什么**:`vllm_ascend/ops/fused_moe/eplb.py:108` 注册的 torch custom op(`direct_register_custom_op`,声明 `mutates_args=["expert_load_view"]` 即原地写)。NPU 实现走 Triton-NPU 内核(`vllm_ascend/ops/triton/eplb.py:86` `record_expert_tokens_triton` → `_record_expert_tokens_kernel`),CPU 走同文件 python 回退。调用点 `routed_experts.py:343`——`quant_method.apply` 返回的 `result.expert_tokens`(**MRV2 MoE 算子顺手输出的每本地专家 token 数**)直接喂入,计算路径零包装。

**语义:一个核内做完"差分 + 门控 + 累加"**:

```
输入:
  expert_tokens      [本地专家数]       ← 算子直出的计数
  expert_load_view   [物理专家数] 视图   ← 常驻设备负载窗口的本次切片
  record_enabled     () bool 设备张量    ← 采样开关(设备值!)
  group_list_type    0=前缀和 / 1=直读计数
  local_expert_start 本 rank 在物理专家空间的偏移

内核(triton/eplb.py:39, 单 block):
  if record_enabled != 0:                          ← 设备侧自选通
      counts = type==1 ? 直读 : current-previous   ← 前缀和差分
      expert_load[start+i] += counts[i]            ← 原地累加进窗口
```

对照 mp-eplb `counted_apply` 的 python 三步(`.to().clamp_min(0)` → 差分 `cat` → `add_`×mask):此处融合为**一个核**。

**为什么必须是 custom op(三个设计理由)**:

1. **图捕获**:`mutates_args` 声明副作用后,图捕获/fake 模式正确处理(带 `_record_expert_tokens_fake` 桩)——算子可捕获进 decode 图,回放地址恒定;
2. **设备值选通**:`record_enabled` 是**设备张量**,每步由 controller `fill_` 翻值——被捕获的同一核回放时按当前值决定记不记,**换采样相位不用重捕图**(`prepare_forward` 里 `should_record_tensor.fill_(...)` 的落点);
3. **全程在 device**:差分/门控/累加单核完成,无主机往返。

**姊妹算子** `ascend_eplb_map_to_physical`(`eplb.py:96` 注册)= log2phy 的**增强版**:`build_expert_replica_routing_table` 构造 rank 感知副本轮转表(`(row + ep_rank + logical_id) % replica_count` 选副本),同一逻辑专家的多副本按 rank/行轮转分流,gather 也是一个 Triton 核——基线"冗余副本负载分摊"的路由侧机制。

**与 mp-eplb 的对照**:

| | 基线此 op | mp-eplb counted_apply |
| --- | --- | --- |
| 计数来源 | MRV2 算子直出 `expert_tokens` | 包装 apply 读 `group_list` 差分 |
| 实现 | 单个融合 Triton 核 + custom op 注册 | python torch 算子(每层每步 3-4 个小核) |
| 选通 | 设备张量,图内自选通 | 无选通(每步都记,EWMA 平滑 dummy) |

实现文档 §8 借鉴清单的"长期项"即指此:MRV2 dispatch 输出计数这条路打通后(依赖实现文档 §11 #7),`counted_apply` 可整体换成此 op——热路径记账从每层 3-4 个小核降到每层 1 个核。

## 4. 建议路线与语义锚点

- **理解混精改造**(为什么有 mp 包):A-1 → A-5 → A-6(驱动 → 状态机 → 执行器),对照实现文档 §5 六条链;细节按需下钻 A-7/A-8。
- **理解基线做法**(mp-eplb 借鉴了什么):B-1 → B-3 → B-4(计数 → 窗口/聚合 → 搬运);异步骨架看 B-5 的 `async_worker.py`。
- **语义锚点(两套共通)**:
  - `log2phy` remap:基线 `routed_experts.py:652`(`topk_ids = self.log2phy[topk_ids]`)= mp-eplb #5 复用的同一钩子;
  - 权重搬运原语:两边都是 HCCL `dist.batch_isend_irecv` P2P(mp 侧加了分代 staging 与 decode 流步间隙 drain);
  - 计数窗口"驻留 device、边界才同步"的三段式:基线/DeepInfer 同构,mp-eplb ring 形态即其移植(§5.3.1)。
