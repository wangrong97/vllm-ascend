# 混精 EPLB(VQ2A8 × 冗余专家 × token 分流)实现说明:修改逻辑、调用链与开关

> 对应设计文档:`/mnt/share/w00608002/work/eplb/EPLB混精结合_规划与权重搬运算法设计.md`
> 代码基线:分支 `eplb_export_mix_precision_v0.30.0_1119`(端到端闭合后 HEAD,2026-11-27;流程见 §5/§7,修复台账见 §12)
> 实现包:`vllm_ascend/eplb/mp/`(9 文件);运行时接线:`vllm_ascend/worker/v2/eplb_mp_driver.py`;测试:`tests/eplb_mp/`(78 用例)
> 本文回答三个问题:**改了什么、怎么被调用、开关如何让修改生效/失效**。
> 性能验证:v1–v4 四轮(plan_only 时代)见 §9;真实迁移三组采集(off/uniform/dynamic,2026-11-27)见 §12.3–12.4,产物在 `output/eplb_pd8_eplb_1125/`。
> **当前状态:混精 EPLB 端到端闭合(2026-11-27)**——类型感知选型 → 真实字节搬运 → 迁移前后对话全对 → 服务不挂 → 三组 profiling 落袋。

---

## 目录

1. [修改总览](#1-修改总览)
2. [演进时间线(V1 → 当前)](#2-演进时间线v1--当前)
3. [开关体系与解析链](#3-开关体系与解析链)
4. [off 基线路径(默认,零行为差异)](#4-off-基线路径默认零行为差异)
5. [生效路径详解(六条链)](#5-生效路径详解六条链)
6. [uniform 变体(不考虑量化位宽)](#6-uniform-变体不考虑量化位宽)
7. [端到端调用链图](#7-端到端调用链图)
8. [如何启用](#8-如何启用)
9. [性能验证结论(v1–v4 四轮)](#9-性能验证结论v1v4-四轮)
10. [测试与验证](#10-测试与验证)
11. [已知边界与接线 TODO](#11-已知边界与接线-todo)
12. [真实搬运 bring-up 修复台账与最终验证(2026-11-23 ~ 11-27)](#12-真实搬运-bring-up-修复台账与最终验证2026-11-23--11-27)
13. [双模迁移:swap(R=0)+ 冗余复制(R>0)](#13-双模迁移swapr0--冗余复制r0)

---

## 1. 修改总览

### 1.1 算法层:`vllm_ascend/eplb/mp/`(与传输/运行时解耦)

| 文件 | 核心对象 | 职责 |
| --- | --- | --- |
| `config.py` | `MPEplbOptions` / `get_mp_eplb_options()` / `MP_EPLB_MODES` | 开关与参数解析校验(五种模式;输入是含 `eplb`/`eplb_options` 键的 dict——由 driver 从环境变量拼装) |
| `cost_model.py` | `CostTable.defaults()/.uniform()`、`amortized_unit_cost()`、`window_load()`、`expert_bytes()`/`bundle_bytes()` | 共享代价模型(`load`=token 量,`c_type`=单位代价) |
| `placement.py` | `BankSlotTable`、`build_linear_baseline()` | 放置真值主机镜像:容量预留、fill/evict/swap 值级变更、设备索引物化(`device_index()`) |
| `planner.py` | `ReplicaAllocator`(阶段 A)、`TCSBPlanner`(阶段 B)、`ExpertMove`、`MigrationPlan`、`primary_rank()` | 冗余分配(摊派贪心)与同类型交换规划 |
| `split_table.py` | `SplitTable`、`weighted_pick()` | 快环分流:route/weight/cdf/ewma 四张固定形状表 + 确定性加权哈希选择 |
| `migrator.py` | `BundleSpec`、`P2POp`、`CommBackend`/`InMemoryCommBackend`、`MigrationExecutor`(`MoveStage`) | bundle 级搬运:evict→swap→fill 两阶段提交状态机(通信后端可注入) |
| `controller.py` | `MPEplbController` | 慢环周期状态机;逐 cycle 可观测日志(`plan_only` 模式已删除,2026-11-28,动态=规划+真实搬运) |
| **`full_ffn_runtime.py`** | `FullFFNBankSlicer`、`FullFFNStaging`、`HCCLCommBackend`、`MPRuntime` | **full-FFN bank 生产接线件**:打包 bank 字节区间切片、staging 装载、HCCL batch isend/irecv、每 rank 桥接层 |
| `__init__.py` | — | 包导出 |

### 1.2 运行时接线:`vllm_ascend/worker/v2/eplb_mp_driver.py`(异步,规划+真实搬运)

| 对象 | 职责 |
| --- | --- |
| `create_mp_eplb_driver(model_runner)` | `load_model` 末尾调用;读环境变量定模式,发现 GS32 专家层,注入记账,构造 `MPRuntime`+`MpEplbDriver`;off/static/无专家层 → 返回 None |
| `_patch_load_accounting(weights)` | **注入式记账**(op2 GS32 无 EPLB 开关):给每层加 `moe_load` 设备缓冲并包装 `apply`——计数是普通 torch 算子,随 decode 图捕获一起回放 |
| `MpEplbDriver.flush()` | 主线程每步一次:stack + zero 两个异步 device 算子 + event 记录,然后把 staged 张量交给后台线程——**主线程不同步设备** |
| `_AsyncFlushWorker` | daemon 线程 + 私有 NPU stream + pinned buffer(上游 vLLM `async_worker` 模式):跨 stream event 对齐 → 异步 D2H → python 窗口 → 推进慢环 |
| `_global_quant_types()` | 从 checkpoint `experts.json` 构造全局 expert→类型映射(layer0 代表;w2 镜像 w13——plan_only 简化) |

### 1.3 修改的既有文件(全部修改点位于开关之后)

| 文件 | 修改点 | 性质 |
| --- | --- | --- |
| `worker/v2/model_runner.py` | ①`load_model` 尾部 `create_mp_eplb_driver(self)`(`:325-329`);②`execute_model` 返回前 `driver.flush()` 无条件逐 rank 执行(`:848-855`,dummy/profile 也跑);③GS32 prefill warmup 对 AsStrided 平铺错误 fail-safe 跳过(56103) | 运行时挂载点 |
| `worker/worker.py` | GS32 prefill warmup **全 rank 一致跳过**(集合前向,单 rank 跳会导致 HCCL aicpu 异常挂死) | 稳定性修复 |
| `quantization/methods/w2a8/vq2a8_gs32_contract.py` | op2 契约:`validate_gs32_options` **拒绝一切** `additional_config.vq2a8` 选项;`gs32_graph_enabled` 从 `enforce_eager`+`cudagraph_mode` 推导执行形态 | 开关迁移的根因 |
| `quantization/methods/w2a8/vq2a8_gs32_format.py` | `out_dim_scale` 低 13 位加载截断;**未提交**:E8M0 scale 接受 U8 字节等价别名(`convert_expert_tensor` 内 `view` 转换) | op2 bring-up / 加载兼容 |
| `quantization/configs/vq2a8_config.py` | `kv_transfer_config` 放行 PD 分离;**未提交**:source-v3 校验接受 U8↔F8_E8M0 同布局别名 | 同上 |
| `worker/v2/aclgraph_utils.py` | capture warmup 后仅清标志不拒绝(dummy NaN 误报) | op2 bring-up |
| `tools/eplb/serve/run_pd_w2a8_eager_graph.sh` | v6 PD 启动器:`EPLB_MODE`/`EPLB_OPTIONS` 经环境变量只注入 D 侧 worker(§8) | 启动入口 |

> **V1 文档所述的 scheme/ops 侧修改(`get_weight` spare 尾槽、`GS32ExpertWeights.mp_eplb/eplb_enabled/moe_load/commit_*` 钩子、`validate_gs32_options` 放行 eplb 键)已全部随 op2 重构移除**——当前 `ops/fused_moe/vq2a8_gs32.py` 不含任何 "eplb" 字样,GS32ExpertWeights 重建为 identity-routes 形态(§2 时间线第 6 步)。

---

## 2. 演进时间线(V1 → 当前)

| 步 | 提交 | 内容 | 对本文档的影响 |
| --- | --- | --- | --- |
| 0 | `3b952ef83` | MP 算法层移植到 perf 分支(V1 文档所述形态:additional_config 开关、GS32 内置记账/提交钩子、spare 尾槽) | V1 基线 |
| 1 | `7b6a6f8f5`/`9e2e4b265`/`02c2fef8a` | GS32 权重布局迁移到**单一打包 full-FFN bank**;新增 `full_ffn_runtime.py`(slicer/staging/HCCL/MPRuntime);cycle 测试重写 | 搬运对象从"每投影 tensor"变为"打包 bank 字节区间" |
| 2 | `79450ab65` | spare 槽 `-1` 哨兵会让内核路由元数据损坏(严格递增被破坏)→ 改"合法占位 ID + `full_ffn_spare_indices` 位置集" | 链④提交钩子判据变化 |
| 3 | `18c9f255d` | 回退 MXFP4 spare donor 代码(死代码) | — |
| 4 | `8b5f75981` | **启动挂死根因**:spare 进入 parameter shape → weight loader 形状不匹配静默杀 worker → DP Coordinator 挂;`get_weight` 移除 spare。另:GS32 warmup 全 rank 一致跳过、AsStrided fail-safe | **spare 容量从 bank 构建中整体移除** |
| 5 | `5fb575459`/`895767b85` | v6 PD 分离启动器(P eager 卡0-3 + D 图模式 B64 卡4-7,MooncakeHybrid) | §8 启动入口 |
| 6 | `3fc41f4e7` | **op2 grouped-FFN 架构适配**:算子调用层重构(-263 行),`GS32ExpertWeights` 重建为 identity-routes 形态(`prepare_identity_metadata` + `full_ffn_expert_ids`/`full_ffn_logical_slots` 设备张量);scheme/ops 的 EPLB 表面全部移除 | 记账/提交改由 driver/runtime 注入 |
| 7 | `3cb7b208c` | controller `plan_only` 模式 + 逐 cycle 可观测日志;MPRuntime 修 **local slot → global expert** 窗口映射(原 enumerate 版本把每 rank 专家错报成 0..N)、`num_experts = 本地数 × ep_size` | 链⑤ |
| 8 | `e5e295a1b` | **异步 MP-EPLB driver(plan-only)**:独立线程+私有 stream+pinned buffer(上游 async_worker 模式);开关改环境变量(op2 契约拒绝 additional_config.vq2a8 选项) | §3/§4/§5 全部重写为当前形态 |
| 9 | `6a6bba0e3` | op2 grouped-FFN kernel 层同步上游 `0ed884e58`(部分移植致 finish 契约错配的整链修复) | op2 链可用 |
| — | 未提交 | E8M0/U8 字节等价别名(vq2a8_config + format) | §2.4 注 |

---

## 3. 开关体系与解析链

### 3.1 五种模式(不变)

```
MP_EPLB_MODE = "off"(默认)| "static" | "dynamic" | "static_uniform" | "dynamic_uniform"
```

`MPEplbOptions` 派生位:`enabled = mode != "off"`、`dynamic = mode.startswith("dynamic")`、`uniform = mode.endswith("_uniform")`。子选项经 `MP_EPLB_OPTIONS_JSON` 传入 `{K, R_vq2, R_mx4, R_asym_vq2mx4, R_asym_mx4vq2, R_per_layer, max_fills, migrate_batch, n_stage, heat_steps, tau_token, tau_slow, tau_revoke, revoke_hysteresis, ewma_lambda, w_lo, w_hi, replica_replan_every, improvement_eps}`(全部有默认值,未知键/越界值硬拒绝)。两个 2026-11-30 新增键:

- **`R_per_layer`(默认 1)**:每层驻留冗余专家数上限(全 rank、全类型合计)。基线 EPLB 与 DeepInfer 的运行点都是每层 1-2 个(DeepInfer decode 每卡 1 个);`R_vq2/R_mx4` 只约束物理 spare 槽容量,该键约束规划器实际填多少。0 = 禁用 fill。注意:副本计数从本层 placement 派生(逐层独立),不再跨层共享 C6 计数器。
- **`migrate_batch`(默认 0)**:迁移 phase 提交粒度。1 = 旧逐 unit 逐窗口边界(43 层需 43 个边界);0 = 批量提交——fill 只写 spare 槽(count-0 组,运行中 decode 不读),所有 unit 的传输在第一个迁移边界一次性 issue + commit,PHASE_MIGRATE 从 43 个边界缩到 1-2 个;staging 池按批量 entry 数扩容(约每层 1 个 bundle,~11MB/层)。N≥2 = 每边界提交 N 个 unit(限制 staging 增长)。D 侧 flush 在批量模式下一次性 drain 全部设备安装,下一边界翻转 log2phy、激活 rotation。

### 3.2 解析链(谁读开关、何时读)

**当前开关走进程环境变量,不再走 `additional_config.vq2a8`**:op2 契约(`vq2a8_gs32_contract.py:10`)规定 `additional_config.vq2a8` 必须为空对象(打包算子自带 gs32 库,执行形态由 `enforce_eager`+`cudagraph_mode` 推导), ascend additional_config schema 也没有 mp-eplb 键——模式只能随进程环境传递(spawn 的 worker 从启动器继承)。

```
run_pd_w2a8_eager_graph.sh
  EPLB_MODE=dynamic EPLB_OPTIONS='{"K":8,...}'
        │  仅注入 D 侧(卡4-7)worker 环境: MP_EPLB_MODE / MP_EPLB_OPTIONS_JSON
        ▼
NPUModelRunner.load_model() 末尾                       # worker/v2/model_runner.py:325-329
  └─ create_mp_eplb_driver(self)                        # eplb_mp_driver.py:188
       ├─ options = get_mp_eplb_options({"eplb": $MP_EPLB_MODE,
       │                                    "eplb_options": $MP_EPLB_OPTIONS_JSON})
       ├─ 非 (enabled and dynamic) → return None        # off/static 两类都不建 driver
       ├─ 遍历 model.named_modules() 找 vq2a8_weights → layers{layer_idx: weights}
       │   (ep_size/ep_rank 取自模块属性 vq2a8_ep_size / vq2a8_ep_rank)
       ├─ ring: 共享计数器+双窗口 → 每层 _patch_load_accounting(weights, 行视图, 融合算子)  # ★链②
       ├─ MPRuntime(options, layers, ep_size, ep_rank, quant_types, comm=None)
       │   └─ controller.bind_geometry(hidden, moe_intermediate)   # 字节核算
       └─ 真实迁移(唯一形态, plan-only 已删除): 位图 ground truth/compat 门/
          HCCL backend/log2phy 挂载/gloo 窗口聚合(链①)
          → return MpEplbDriver(runtime, ep_size, ep_rank, counters, window_pair)
```

要点:开关只解析一次(driver 创建时);运行期所有分支只判断 `options.*`。**static 模式当前生产路径不驱动**(`create_mp_eplb_driver` 对非 dynamic 一律返回 None;`run_static_once()` 仅测试/手工调用)。

### 3.3 每步驱动点

```
NPUModelRunner.execute_model() 返回前                   # model_runner.py:848-855
  driver = getattr(self, "_mp_eplb_driver", None)
  if driver is not None: driver.flush()                 # 每个 rank 每步无条件执行
                                                        # (含 dummy/profile 步——见链③说明)
```

---

## 4. off 基线路径(默认,零行为差异)

`MP_EPLB_MODE` 未设(默认 off)时:

| 集成点 | off 行为 | 基线对照 |
| --- | --- | --- |
| `create_mp_eplb_driver` | 直接 return None,`_mp_eplb_driver = None` | driver/worker 线程不存在 |
| `_patch_load_accounting` | 不执行——每层无 `moe_load`,`apply` 未包装 | 逐比特同基线 |
| `execute_model` 尾部 | `driver is None` 跳过 flush | 零开销 |
| GS32ExpertWeights | 无任何 EPLB 属性(op2 重构后本就不含) | 逐比特同基线 |
| bank 构建 | `build_full_ffn_bank(layer, layer_spec, *, swiglu_limit)`——**无 spare 参数**,bank 第 0 维=活跃专家数 | 与基线完全一致 |
| `additional_config.vq2a8` | 契约强制为空(op2 对所有模式一致) | — |

---

## 5. 生效路径详解(六条链)

> 当前实现形态:ring 计数窗口(累计模式,**唯一形态**)+ 真实搬运执行链(§12 台账收敛后)。
> 2026-11-28 起 `MP_EPLB_FLUSH`/`MP_EPLB_FUSED_ACCOUNTING` 开关删除——v4 逐步形态
> 在 EP2 下确定性 wedge(首窗口瞬时计数致双 rank 规划发散→swap 重复暂存),已连带移除;
> 融合记账算子成为真实搬运模式下的唯一记账形态。

### 5.1 链①:driver 创建(加载期,一次)

```
create_mp_eplb_driver(model_runner)                     # eplb_mp_driver.py
  ├─ 开关解析: MP_EPLB_MODE/OPTIONS_JSON → options
  │            MP_EPLB_P2_SYNC(默认0)
  │            (PLAN_ONLY/MIGRATE_UNSAFE/FLUSH/FUSED_ACCOUNTING 开关均已删除:
  │             dynamic=规划+真实搬运[唯一形态], ring 累计+融合算子)
  ├─ layers = {layer_idx: weights}                      # named_modules 找 vq2a8_weights
  │  同时收集: local_to_global(bank 槽序→全局 id, 保留 inventory 序, 不排序)
  │            inventories(全量逐层 inventory) / module_quant_types(逐层 ground truth)
  │            routed_modules(AscendRoutedExperts 模块, 供 log2phy 挂载)
  ├─ ring 模式: 共享计数器 counters[L, 本地专家](int64, device) + 双窗口 window[2][W,L,E]
  ├─ ★ for row, weights: _patch_load_accounting(weights, counters[row] 行视图, use_fused_op=True)
  │     fused_counted_apply = 原 apply 之后 ascend_eplb_record_expert_tokens(融合核) # 图内, 地址恒定
  ├─ MPRuntime(...) + bind_geometry
  └─ 真实迁移(唯一形态, 无条件执行):
       resident_mask 补齐(#2) → 逐层 FullFFNBankLayout(偏移按 bank 精度位图推导)
       → ★位图 ground truth: 读本 rank gate_w4/down_w4(逐槽 mxfp4 位, 打包时写死)
         + EP all_gather → 全 rank 确定性共享 slot_type(rank, layer, proj, slot)
       → enable_real_migration(device_group, bank_getter, layout_getter, type_getter)
       → executor.compat_checker = 字节兼容门(位图判定, 全 rank 一致)
       → P2 索引同步默认关(UNSAFE 下保持线性基线, MP_EPLB_P2_SYNC=1 重开)
       → driver._worker.enable_global_window_consistency(device_group)
       → ★log2phy 挂载: 恒等张量 [全局专家] 附到全部 43 个 MoE 模块(#5 接线)
```

量化类型:逐层逐投影(该权重 43 层 43 个不同 (w13,w2) 集合);**槽位字节几何的 ground truth 是 bank 位图**,加载 inventory/experts.json 仅用于定 arriving 专家尺寸与成本估计。

### 5.2 链②:负载采集(每步 forward,注入的包装内)

```
counted_apply(hidden, group_list, group_list_type, swiglu_limit)
  ├─ result = 原始 apply(...)                           # 计算不变
  └─ ★ counts = group_list 差分/直读 → moe_load.add_(counts)  # 行视图原地累加
```

`moe_load` 是共享计数器的行视图(本地槽位索引);类型加权时间份额(EWMA)由慢环消费时折算。

### 5.3 链③:ring flush(主线程,每步 2 个异步 device 算子)

```
MpEplbDriver.flush()                                    # 每个 execute_model 尾部, 含 dummy 步
  ├─ _drain_device_commits()                            # 真实迁移: 见链⑥(每步一层)
  └─ ring 模式:
       window[row].copy_(counters); counters.zero_()     # 仅此两个 stream 序算子
       row==W-1(窗口边界): window_free[buf]?
         ├─ 是 → event.record + submit_window(双缓冲交替)
         └─ 否 → 告警并丢弃该窗(绝不阻塞 decode)
  (per_step 回退形态: stack(43)+zero+每步 submit_step, 即 v4)
```

### 5.3.1 ring 优化原理(为什么 86 算子 → 2 算子)

开销不在拷贝的字节数(每层仅 512B),而在**每步往 decode 流上塞多少个算子**——每个算子固定付出主机提交+设备流分发的启动成本,且打断回放间接连流水。

```
旧 v4(每层独立 moe_load × 43 个张量), 每个 step 的 decode 流序列:
step N:   [replay][stack拷贝×43][zero×43]      ← 86 个小算子串在回放之间
step N+1: [replay][stack拷贝×43][zero×43]
                    + 每步 1 个 event + 1 次 D2H(私有流)
          86 × ~65µs ≈ 5.8ms/步(实测 v4: TPOT 45.6→51.4)

新 ring(counters[43,64] 单张量, 层=行视图, 图内 add_ 地址恒定):
step 0..41: [replay][copy][zero]               ← 每步固定 2 个算子
step 42:    [replay][copy][zero][record事件] ── 提交整窗, 切 B 缓冲
step 43:    [replay][copy][zero]               ← 写另一缓冲, 与 worker 并行
```

两个支点:

1. **合并张量消 stack**:43 层计数合并为一个常驻张量后,"收集 43 层"不再需要 43 次 stack——数据本来就在一起,一个 `copy_` 整块快照进环形槽(2KB),一个 `zero_` 整块清零;流序保证 copy 看到本步累加、下次回放读到清零(与旧形态同一不变量)。
2. **合并同步点消每步 D2H**:慢环语义是热窗口攒满 43 步才规划,窗口中途无人消费——每步搬快照回主机是过度同步。改为整窗搬一次(≈956KB,毫秒级),后台线程再逐行重放 43 步语义(`record_step`/launches 计数逐步累加,与旧形态**逐位等价**,测试锁定)。

```
边界竞争(双缓冲):
decode 流:  ... 写满 A ─提交A→ 写 B ......... 写满 B ─提交B→ 写 A
worker:              收 A → all_reduce → D2H → 标记 A free
                     (毫秒级 vs decode 43 步 ≈1.3s, 余量巨大)
极端情况: 下次边界 A 仍未 free → 丢弃该窗+告警(记账降级, 绝不阻塞 decode)
```

| | 旧 v4 | 新 ring |
|---|---|---|
| 每步 decode 流算子 | 86 | **2** |
| 事件/入队 | 每步 | 仅边界 |
| D2H 频率 | 每步 | 每 43 步一次 |
| 跨流同步 | event/步 | event/43 步 + 双缓冲 + 忙则丢 |
| 实测开销 | +5.8ms/步 | ~0.1ms 量级(待真机标定) |

即 DeepInfer `step()` 三段式的移植:**计数常驻 device → 每步只做窗口写入+清零 → 边界才碰主机**;贵的是次数不是字节,故解法=合并张量+合并同步点。

### 5.4 链④:窗口边界同步与全局一致性(后台线程,私有 stream)

```
_AsyncFlushWorker._loop()                               # daemon "mp-eplb-async"
  window 提交(真实迁移, 全局一致模式):
  ├─ stream.wait_event(event)                           # 等 decode stream 写完窗口
  ├─ live_scatter_index(): 本地槽→逻辑专家(按存活 mirror; 缺失回退线性位置)
  ├─ global_window[W,L,全局].index_copy_(2, 列索引, 本地窗口)
  │    + EP all_reduce                                  # 各 rank 贡献互补列, 求和后
  │                                                      # 每个 rank 拿到同一份全局负载
  ├─ pinned D2H(non_blocking) + stream.synchronize()
  └─ for 43 行: feed_global_window(行)                  # 慢环一次推进 43 步
  per_step 提交(plan_only/回退): 位置零填充 → feed_global_window(单步)
```

### 5.5 链⑤:慢环周期状态机

```
PHASE_HEAT    43 步累计窗口 → _run_planning()
_run_planning():
   loads/unit_costs(逐层窗口聚合) → ReplicaAllocator(每 replica_replan_every 周期)
   → TCSBPlanner.plan(字节不兼容候选: 跳过并按对拉黑)
   → ★units = 每 move × 全部 43 层交错((layer,[move]) 序列)
     非末层 unit 包 _MoveCarrier(冻结 move 的影子, apply_mirror=False)
   → 可观测日志(experts_active/rank_loads/top5/moves/expected_cost)
PHASE_MIGRATE  每 on_step 消费一个 unit:
   begin:  prepare_layer(兼容门→staging entry 分配→rank 对称 P2POp) + issue
   end:    commit_layer → 计数(applied/skipped, 逐层日志)
   units 尽 → migrate done 日志 → _finish_cycle(清窗口回 HEAT)
plan_only 门控: migrate 相直接记 "would migrate" 并 _finish_cycle_plan_only
```

### 5.6 链⑥:真实迁移执行链(双流 + 延迟设备提交)

```
prepare_layer(migrator.py):
   evict→swap→fill 排序; ★compat_checker(位图)不过 → 整 move 丢弃(日志)
   staging: 每(move,投影)1 个全量 entry(weight+table+row_scale)
   _ops_for_field: rank 对称(send/recv 两侧配对, P2POp 携带 src_slot)
issue → HCCLCommBackend.issue(migration stream, 全程与 decode 重叠):
   send: FullFFNBankSlicer(位图 layout 字节区间, 优先 op.src_slot)
   recv: 分代 staging 池(增长重绑=新代, 记录 last_generation)
commit_layer(后台线程):
   comm.wait(失败→状态机回退 WAITING, 该层丢弃)
   → ★延迟设备提交队列: (layer, install_plan+代, index_syncs) 入队, 不直接写设备
   → placement 镜像变更仅在 move 的末层 unit(MoveCarrier 门控)
drain(主线程 flush 内, decode stream 步间隙, 每步一层):
   decode 等 transfer-done 事件 → drain_device_commits(1 层)
   → install: staging→槽位 copy_(按槽尺寸前缀, underrun 响亮跳过)
   → P2 索引刷新(默认关) → 记 install-done 事件(migration 流等它再发下周期)
   → ★周期完全落位(pending==0 且离开 migrate 相)才重建 log2phy
     (logical→physical = rank*local+slot), token 经 topk_ids=log2phy[...] 重定址
```

---

## 6. uniform 变体(不考虑量化位宽)

同一管线、三处算法差异,全部由 `options.uniform` 门控(controller 层,**不受 op2 重构影响**):

| 环节 | typed(`static`/`dynamic`) | uniform(`*_uniform`) | 门控位置 |
| --- | --- | --- | --- |
| 代价表 | `CostTable.defaults()`(α_vq2=1/α_mx4=1.8 + launch) | `CostTable.uniform()`(c_type≡1.0,均衡=token 条数) | `controller.__init__` |
| 冗余价值 | `value/bytes` 密度(VQ2 复制性价比 1.9×) | 纯 `value = load/(replicas+1)` | `ReplicaAllocator.allocate` |
| 冗余预算 | R_vq2/R_mx4 两池分流 | 单池(R_vq2+R_mx4 总量;某类型无空槽时跳过不阻塞) | 同上 |
| 字节核算 | 真实 bundle bytes,`B_r` 硬约束 | bytes≡1 → 退化为容量约束 | `controller.bind_geometry` |

**物理边界两模式一致**:bank 类型刚性、swap 同类型、`logical_slots` 单值映射。

---

## 7. 端到端调用链图

```
                ┌──────── 加载期(driver 创建, 仅 dynamic)──────────────┐
serve 脚本 EPLB_MODE/EPLB_MIGRATE/PROF_DIR_* → D 侧 worker 环境变量
 ─▶ create_mp_eplb_driver
     ├─ ★共享计数器+双窗口(ring) / ★_patch_load_accounting(行视图)
     ├─ 真实迁移: 位图 all_gather + layouts + compat 门 + HCCL backend
     └─ ★log2phy 恒等张量 → 43 个 MoE 模块(#5)
                └────────────────────────────────────────────────┘
                ┌──────── 每步 forward(decode 图内)──────────────┐
router → topk_ids ──(迁移翻转后)──▶ log2phy[topk_ids] 重定址
counted_apply: 原 GS32 投影 + ★moe_load.add_(counts)
                └────────────────────────────────────────────────┘
                ┌──────── 每步 execute_model 尾(主线程, decode 流)──┐
flush():
 ★window[row].copy_(counters) + counters.zero_()        # 2 个异步算子
 边界: submit_window(双缓冲, 占用则丢)
 ★drain(1 层): 等 done 事件→install(槽前缀)→记 install-done→
   周期落位才重建 log2phy
                └────────────────────────────────────────────────┘
                ┌──────── 后台线程(私有 stream)─────────────────────┐
window: wait_event → 按存活 mirror 散射到逻辑专家列
 → ★EP all_reduce(全局一致) → pinned D2H → 43 步喂慢环
per_step 回退: 位置零填充 → 单步喂入
 慢环: HEAT 43 步 → planning(禁配对+units 全层) → MIGRATE 逐 unit
   issue(migration stream, P2P 配对) → commit(wait→延迟队列)
                └────────────────────────────────────────────────┘
```

---

## 8. 如何启用

### 8.1 PD 分离服务(v6 启动器,当前标准形态)

```bash
tools/eplb/serve/run_pd_w2a8_eager_graph.sh            # 仓库内
# 形态:P(卡0-3) eager :9001 + D(卡4-7) 图模式(B 桶自动推导) :9002,
#       DP4×EP4, MooncakeHybrid + proxy 8000
# 关键变量:MODEL_P/MODEL_D(默认同源)、QUANT=auto|fp8|vq2a8、
#           EPLB_MODE=off|dynamic|dynamic_uniform、EPLB_OPTIONS='{"K":8,...}'
#           EPLB_MIGRATE=1(+EPLB_MIGRATE_UNSAFE=1)=真实搬运 bring-up(见 §11 #1)
# eplb 开关仅注入 D 侧:P 侧无 driver(逐比特基线)
```

注:op2 契约下 `additional_config.vq2a8` 必须为空;gs32 算子由打包产物自带;执行形态由 `enforce_eager`+`cudagraph_mode{FULL_DECODE_ONLY}` 推导。V1 文档的 `run.sh`+`MP_EPLB_MODE` 变量方式已被取代。

### 8.2 性能采集工具链

| 脚本 | 用途 |
| --- | --- |
| `tools/eplb/eval/run_eplb_perf_gsm8k.sh` | 三组(off/dynamic/dynamic_uniform)串行:PD 起 → smoke → aisbench perf(GSM8K) → 归档 |
| `tools/eplb/eval/autopilot_perf_collect.sh` | 无人值守采集 |
| `tools/eplb/eval/schedule_perf_collect.sh` | 定时调度 |

### 8.3 模式选择

| 场景 | 推荐 |
| --- | --- |
| 回归基线 / 灰度发布 | `off`(默认,零开销) |
| 观察慢环行为/负载分布(不改放置) | `dynamic`(当前即 plan_only,逐 cycle 日志) |
| 混精感知 vs 标准对照 | `dynamic` vs `dynamic_uniform` |
| **swap-only vs 冗余复制** | `R_vq2=0`(默认,纯交换) vs `R_vq2>0`(副本+交换共存,§13) |
| `static`/`static_uniform` | **当前生产路径不驱动**(仅测试/手工 `run_static_once()`) |

---

## 9. 性能验证结论(v1–v4 四轮)

### 9.1 数据产物与口径

- 产物 `output/eplb-perf-1118-1500/`:7 组 × 300 请求(v1 三组 + v2 接线组 + v3 DSpark 三组),每组含 `gsm8k.csv/json`(客户端汇总)、`gsm8k_details.jsonl`(逐请求)、`db_data/*.db`(逐 token 时间戳,`numpy_store` blob 可完整还原时间线)。v4 仅 SUMMARY 汇总口径,原始明细未归档。
- 口径:TPOT=(末 chunk−首 chunk)/(输出 token−1),由服务端时间戳还原(与 aisbench 客户端 TPOT 一致:off 30.49 vs 30.5 ms);ITL 取首 chunk 之后的纯 decode 间隙(剔除 TTFT 间隙);配对检验按题目 data_id 同题配对(n=300,排除题目难度混杂)。
- 局限:torch profiler trace(v1–v3)未随编排归档;§9.4 的 flush 分段耗时来自接线期间的分段计时(SUMMARY.md 记录),端到端数字均由逐 token 时间线独立复算核验(复算脚本 `output/scripts/analysis/verify_perf_1118.py`)。
- 负载:GSM8K 300 条 batch8、PD 分离(P 卡0-3 eager / D 卡4-7 full_graph B64)、DP4×EP4;D 侧三模式 off / dynamic / dynamic_uniform。

### 9.2 四轮总览

| 轮 | driver 形态 | 关键数字 | 结论 |
| --- | --- | --- | --- |
| v1 | **未接线**(配置注入但周期不跑) | 三组 TPOT/吞吐差异 <2%,配对 p>0.12 | MP-EPLB 未被驱动,三组字节级等价 |
| v2 | plan_only 同步 flush(主线程 .cpu()) | 配对 ΔTPOT **+6.18ms(+20.3%)** t=12.4;ITL p90 29→55ms、100–300ms 停顿 ×10.6(p50 几乎不动) | 开销呈**突发型停顿**而非均匀变慢;根因=D2H 同步等 stream 排空 |
| v3 | 同步 flush × DSpark 投机 | flush 恒定 +6.6~7.5ms(相对 +14~16%);DSpark 本身 TPOT +52%——token/chunk 1.076→1.129,有效接受仅 ~5% | flush 开销与步长无关(纯固定开销);draft 接受率是投机负收益主因 |
| v4 | **异步 driver**(本文档所述形态)+ op2 链 | TPOT 45.6→51.4ms(+12.7%),残余 ~5.8ms/步 | python/D2H 阻塞已消除;残余=主线程每步提交的 43 层 stack+zero device 算子在 decode stream 排队 |

### 9.3 v1(未接线):三组统计等价

详细结果(GSM8K 300 条 batch8,客户端口径,源自各组 `gsm8k.json`):

| 指标 | eplb=off | eplb=dynamic | eplb=dynamic_uniform |
| --- | --- | --- | --- |
| Benchmark Duration | 262.9 s | 260.8 s | 261.7 s |
| Request Throughput | 1.1413 req/s | 1.1501 req/s | 1.1462 req/s |
| Output Token Throughput | 242.62 tok/s | 247.25 tok/s | 241.18 tok/s |
| Total Token Throughput | 403.91 tok/s | 409.78 tok/s | 403.15 tok/s |
| TTFT avg | 351.8 ms | 347.7 ms | 347.0 ms |
| TPOT avg | 30.5 ms | 29.8 ms | 30.8 ms |
| E2EL avg / P99 | 6764.5 / 16773.1 ms | 6709.6 / 16080.7 ms | 6761.8 / 16819.4 ms |
| Total Generated Tokens | 63776 | 64492 | 63126 |
| Failed Requests | 0 / 300 | 0 / 300 | 0 / 300 |

配对检验(按题目 data_id 同题配对,排除 token 数漂移与题目难度混杂):

| 配对(相对 off) | ΔTPOT | t | p(双侧) |
| --- | --- | --- | --- |
| dynamic | −0.72ms(−2.4%) | −1.57 | 0.117(不显著) |
| dynamic_uniform | +0.27ms(+0.9%) | +0.73 | 0.466(不显著) |

30s 分桶吞吐全程 8 桶三组交叉领先、无时间趋势——配置注入只是"字面存在",周期调度未被 model runner 驱动。

### 9.4 v2(plan_only 接线):开销形态是突发停顿,不是均匀变慢

详细结果(off 与 dynamic 未接线两组为同日基线,接线组 `eplb_dynamic_plan_only_wired`):

| 指标 | eplb=off | dynamic(未接线) | dynamic(plan_only 接线) |
| --- | --- | --- | --- |
| Benchmark Duration | 262.9 s | 260.8 s | 309.7 s(+18%) |
| Request Throughput | 1.1413 req/s | 1.1501 req/s | 0.9687 req/s(−15%) |
| Output Token Throughput | 242.62 tok/s | 247.25 tok/s | 206.14 tok/s(−16.6%) |
| Total Token Throughput | 403.91 tok/s | 409.78 tok/s | 343.03 tok/s |
| TTFT avg | 351.8 ms | 347.7 ms | 356.3 ms(+1.3%) |
| TPOT avg | 30.5 ms | 29.8 ms | 36.7 ms(+23%) |
| E2EL avg / P99 | 6764.5 / 16773.1 ms | 6709.6 / 16080.7 ms | 8081.0 / 20271.8 ms |
| mp-eplb cycle | — | — | 808(4 rank × ~202) |
| Failed Requests | 0 / 300 | 0 / 300 | 0 / 300 |

均摊口径 +6.18ms(+20.3%,t=12.4,p<1e-28),但逐 token ITL 谱高度右偏:

| 指标 | off | dynamic(接线) | 变化 |
| --- | --- | --- | --- |
| ITL p50 | 26.0 ms | 27.4 ms | 几乎不动 |
| ITL p90 | 29.3 ms | 55.2 ms | **×1.9** |
| ITL p95 | 52.0 ms | 90.0 ms | ×1.7 |
| ITL p99 | 56.0 ms | 176.8 ms | **×3.2** |
| 100–300ms 停顿次数 | 177 | 1881 | **×10.6**(净增 ~1700 次) |
| 300ms–1s / >1s 停顿 | 223 / 96 | 220 / 102 | 不变 |

**flush 各阶段耗时**(同步实现,每个 decode 步都跑;SUMMARY.md 接线期间分段计时):

| # | 阶段 | 内容 | 耗时 |
| --- | --- | --- | --- |
| 1 | `stacked_local_loads()` | 43 层 torch.stack + 43× zero_() | ~0.1 ms |
| 2 | `stacked.cpu()` | D2H 同步,等 NPU stream 排空 | **~2–4 ms(最大头)** |
| 3 | global_rows 构建 | 43×256 python list 切片拼接 | ~0.5 ms |
| 4 | `record_step` ×43 层 | python dict 循环(256 专家/层) | ~1–2 ms |
| 5 | `controller.on_step_end` | 状态机 + 每 43 步一次 planning | 摊销 ~0.2 ms |

分段合计 ~6.9ms/步,与配对实测 ΔTPOT +6.18ms 两种独立口径互证。#2 的 `.cpu()` 在 full_graph decode 下等当步 graph replay 排空,时长随积压浮动——这正是停顿呈 100–300ms 突发而非均匀 +7ms 的根因;>300ms 停顿数与基线持平,说明它不制造新的大 stall,只是把 decode 流水打断。planning 非主因:~5ms/cycle × ~202 cycle/rank(共 808,4 rank)≈ 1s/rank,占压测时长(309.7s)<1%。

### 9.5 v3(DSpark 投机):flush 开销与步长无关,投机本身负收益

详细结果(DSpark 5 draft tokens,非投机 off 为 v1 同日基线):

| 指标 | 非投机 off | DSpark off | DSpark dynamic | DSpark uniform |
| --- | --- | --- | --- | --- |
| Benchmark Duration | 262.9 s | 391.2 s | 455.0 s | 457.6 s |
| Request Throughput | 1.1413 req/s | 0.7668 req/s | 0.6594 req/s | 0.6555 req/s |
| Output Token Throughput | 242.62 tok/s | 160.04 tok/s | 141.58 tok/s | 139.36 tok/s |
| TTFT avg | 351.8 ms | 402.2 ms | 433.8 ms | 414.5 ms |
| TPOT avg | 30.5 ms | 46.4 ms | 53.0 ms | 53.9 ms |
| E2EL avg / P99 | 6764.5 / 16773.1 ms | 10065.9 / 24844.3 ms | 11714.1 / 28574.3 ms | 11755.8 / 29297.2 ms |
| mp-eplb cycle | — | — | 745 | ~700 |
| Failed Requests | 0 / 300 | 0 / 300 | 0 / 300 | 0 / 300 |

配对检验(相对 DSpark off):

| 配对 | ΔTPOT | t |
| --- | --- | --- |
| DS-dynamic | +6.57ms(+14.1%) | 21.9 |
| DS-dynamic_uniform | +7.53ms(+16.2%) | 22.4 |

- **flush 绝对值恒定**(6.6~7.5ms,与非投机 +6.18ms 同量级)→ 纯 python/同步固定开销,与模型计算步长无关。ITL 同样突发形态:p50 46.3→47.9ms 不动,p90 48.3→96.6ms(×2.0),100–300ms 停顿 89→4671(×52,基数低因投机步长更长、天然吸收抖动)。
- **DSpark 本身负收益**:DS-off vs 非投机 off 配对 TPOT 30.5→46.4ms(+52.3%,t=42.9),吞吐 −34%。token/chunk 1.076→1.129(非投机组 1.076 为 SSE 本底合并率)——每步平均仅多产出 ~0.05 个 token,5 draft 的有效接受 ≈1%;draft 与 vq2a8 noperm-export target 分布不匹配是首要嫌疑。
- slow ring 投机下照常运转(745/~700 cycle),三组 0 失败。

### 9.6 v4(op2 链 + 异步 driver):python/D2H 阻塞已消除,残余 stream 排队

异步管线把 flush 拆成两段(`eplb_mp_driver.py`):主线程每步只提交 **43 层 stack+zero(每层 2 个 device op)+ 1 个 event record**;daemon 线程(`mp-eplb-async`)在私有 NPU stream 上 `wait_event` → pinned `non_blocking` D2H → 窗口构建+`record_step` → planning——后四段全部移出 decode 关键路径。

详细结果(仅 SUMMARY 汇总口径,明细未归档;口径:8K 输入 × 16 并发、定长 512 输出 ignore_eos、DSpark 5 draft、图桶 [6..96],与非投机 v1–v3 不可横向比):

| 指标 | off | dynamic | dynamic_uniform |
| --- | --- | --- | --- |
| wall | 55.4 s | 61.0 s | 62.9 s |
| TPOT | 45.6 ms/tok | 51.4(+12.7%) | 51.7(+13.4%) |
| TTFT p50 | 3.3 s | 3.3 s | 5.3 s |
| E2E p50 | 26.5 s | 29.2 s | 31.9 s |
| 定长输出吞吐(512×16/wall) | 147.9 tok/s | 146.5 | 130.4 |
| mp-eplb cycle | — | 104 | 96 |

**慢环各阶段耗时对照**(v2 同步 vs v4 异步):

| 慢环阶段 | v2 同步 flush(主线程) | v4 异步 driver |
| --- | --- | --- |
| 记账 stack+zero(43 层) | 主 stream,~0.1 ms | 主 stream 提交,排队 **~5.8ms/步(残余主源)** |
| D2H 传输 | `.cpu()` 同步 2–4ms(突发停顿根因) | 私有 stream pinned buffer,0 阻塞 |
| 窗口构建 + record_step | 主线程 ~1.5–2.5ms python | 后台线程,0 阻塞 |
| planning(每 43 步) | 主线程 ~5ms/cycle(摊销 ~0.2ms/步) | 后台线程,0 阻塞 |
| 端到端实测 | +6.18-6.9ms/步(+20-23%) | +5.8ms/步(+12.7%) |

TPOT 45.6→51.4ms,104 cycle 正常运行 0 失败;残余 ~5.8ms 归因主线程提交的 stack+zero 在 decode stream 排队(间歇性抢占 stream,与 v2/v3 突发形态同源)。

### 9.7 负载上限、结论与生产化路径

负载侧上限:gsm8k batch8 下热点专家 rows/平均仅 **1.15×**,planner 每 cycle 8–28 个 moves——**负载天然均匀,EPLB 在此负载下无收益空间**(dynamic vs dynamic_uniform 全程无差也印证)。要验证 EPLB 增益需换领域集中/大 batch 热点负载。

- 算法收益 = 0 由负载上限锁死(与实现无关);dynamic vs uniform 各轮配对均无差(flush 路径相同,仅 planner cost table 不同)。
- 当前唯一可测的 EPLB 影响是"开着的代价":未接线零代价;接线后 +5.8~7.5ms/步(相对 +12.7~20.3%),形态为 p90/p99 抬升的突发停顿;异步化后残余 ~5.8ms stream 排队。
- 数据质量:各组输出 token 数有 ±1% 自然漂移(63126–64492),跨组比较以 TPOT/配对口径为准,Duration/吞吐仅作参考。

生产化路径(数据支持):降频 flush(窗口边界才传,÷43)+ stack/zero 移出主 stream(独立 stream 提交+事件对齐)+ 向量化窗口构建 → 开销可从 ~6ms/步降到 <0.5ms/步(<1%),此后 dynamic 与 off 的差距只剩 planner 决策质量本身。该路线已被 DeepInfer 生产实现验证(计数驻留 device、每步仅窗口写入+清零、边界一次 all_reduce、向量化 planner、inplace shuffle),逐项对照与可移植点见《[DeepInfer_EPLB算法设计分析](DeepInfer_EPLB算法设计分析.md)》。

**降频 flush 已实施(2026-11-23,ring 形态,`MP_EPLB_FLUSH=ring` 默认)**:计数改为单个常驻 device 共享张量 `[43 层, 本地专家]`(各层持行视图,in-graph `add_` 不变),每步仅提交 **2 个异步 device op**(`window[i].copy_(counters)` + `counters.zero_()`,DeepInfer `step()` 同构);D2H 只在 heat 窗口边界(每 43 步)发生,双窗口缓冲防跨 stream 竞争(在途未完则丢弃该窗口并告警,绝不阻塞 decode);边界后由后台线程逐行重放 43 个 `record_step`——launches/窗口语义与逐步形态逐位等价(CPU 测试 `test_ring_feeding_equals_legacy_per_step_feeding` 验证)。(2026-11-28 注:per_step 回退开关与 v4 逐步形态已删除,ring 累计为唯一实现——per_step 首窗口瞬时计数在 EP2 下致双 rank 规划发散而 wedge;同日层次1 升级为累计模式[窗口边界一次快照+清零],层次2 融合记账算子为真实搬运唯一形态。)**预期消掉 v4 残余 ~5.8ms/步的 stack 排队(86 op→2 op),待真机重新标定 §9.6 的数字。**

---

## 10. 测试与验证

```bash
# 本仓 CPU 单测(74 用例):
PYTHONPATH=/usr/local/python3.11.10/lib/python3.11/site-packages \
  /usr/bin/python3 -m pytest tests/eplb_mp -q

# 既有 VQ2A8 契约回归(off 不破坏基线):
PYTHONPATH=... /usr/bin/python3 -m pytest tests/ut/quantization/test_vq2a8_gs32_*.py -q
```

覆盖矩阵:开关解析(5 模式/非法拒绝/未知键/w_lo≥w_hi)、代价恒等式与 1.9× 字节比、放置镜像、ReplicaAllocator(typed 双池/uniform 单池/滞回/主副本保护)、TCSB(同型交换/K 预算/EP=1 退化)、SplitTable(确定性/clip/EWMA 不进选择)、提交协议、GS32 门控(**已重写为 full-FFN bank 形态**,含 plan_only cycle)。

真机验证:PD 分离 DP4×EP4 下 32/32 对话 + 300/300 压测(v2)、DSpark 下 300/300(v3)、op2 链 8K 输入×16 并发(v4),全部 0 失败;slow ring 真实运行 808/745/104 cycle(v2/v3/v4)。

---

## 11. 已知边界与接线 TODO

| # | 项 | 状态 | 说明 |
| --- | --- | --- | --- |
| 1 | `plan_only` → 真实迁移切换 | **✅ 端到端闭合(2026-11-27)**:`EPLB_MIGRATE=1 EPLB_MIGRATE_UNSAFE=1` 生效形态经全链真机验证——类型感知 planner(`d266eddf2`,swap/fill 候选先过槽位类型对)→ 全层 units 迁移(cycle 逐层 50 applied)→ gloo 控制面聚合(`458bbc89b`,楔死根因修复,DP 非锁步下 device all_reduce 与图内 all2all 顺序错配)→ migration stream P2P + 分代 staging + decode 流步间隙 install → log2phy 周期落位翻转。dynamic/uniform 迁移后对话 **32/32+8/8 全对**、五轮负载零挂;三组 profiling(P+D 双侧 17~18G/组)已采 | 待办:UNSAFE 门摘除前的 #3/#5 深化、combine 侧 expert_map 观察项、性能对比分析(数据已齐) |
| 2 | `_sync_device_indexes` 写 `weights.resident_mask` | **已修(2026-11-23)**:driver 在真实迁移模式下为每层分配全局尺寸 `resident_mask`;P2 写入按局部 id 空间越界守门(全局 id 超出 bank 局部空间时跳过并告警,不再 AttributeError/IndexError) | 越界跳过意味着非线性放置的设备索引仍停留在线性基线——彻底解决依赖 #5 全局 id 路由 |
| 3 | spare 容量(bank 尾槽) | **已恢复(2026-11-28,`95700d8b7`)**:build_full_ffn_bank 支持 spare 尾槽(-1 哨兵→first_live 字节副本,79450ab65 方案);GS32ExpertWeights 记录 spare_indices;log2phy 升级为 rank 感知轮转(多副本分流);窗口散射改 index_add_(多副本聚合)。开关:`R_vq2/R_mx4 > 0` 自动启用;R=0 保持 swap-only(零行为变化)。内核问题已澄清:count=0 组无问题,根因是 -1 哨兵破坏路由元数据递增不变量 | 首次启用需真机验证 fill/evict + 对话正确性 |
| 4 | w2 类型映射 | **已修(2026-11-25 bring-up)**:类型表 per-projection + per-layer(该权重 43 层有 43 个不同 (w13,w2) 集合),ground truth 取自加载 inventory(`layer.vq2a8_quant_types`,bank 即按它打包),experts.json 仅兜底;placement mirror 改为单槽索引 + 槽位类型对模型,字节不兼容 move 在 prepare 阶段被确定性过滤 | **planner 已类型感知(2026-11-27,`d266eddf2`)**:swap/fill 候选先过槽位类型对,不再浪费 K 预算在被拒对上;cost 估计仍用 layer0 全局近似(仅决策质量) |
| 5 | dispatcher 非线性路由 | **bring-up 形态已接线(2026-11-25)**:复用 v1 `log2phy` 钩子——driver 在 D 侧每个 MoE 模块挂共享恒等张量,迁移周期完全落位后(pending==0 且离开 migrate 相)按存活 mirror 重建值,`topk_ids=log2phy[topk_ids]` 把迁移专家的 token 重定址到新 (rank,slot);图捕获安全(值更新);P 侧无 driver 保持线性 | 待 8 卡 PD 实测对话正确性;combine 侧 expert_map 语义未动(assist 驱动,观察项) |
| 6 | 快环 `SplitTable` 查表插入 routed_experts 路由后 | 算法与单测完成,管线插入待接 | 依赖 #1/#5 |
| 7 | EP dispatch 路径 validity 失败 | `npu_moe_distribute_dispatch_v2` 路径 43/43 失败(identity 路由直测 PASS;e5e295a1b 已知未解,根因锁定 dispatch 输出) | 影响 dispatch 形态,all2all 形态不受阻 |
| 8 | model_runner.py:850 注释过时 | flush 注释仍称"含 EP-group all_gather"——异步 driver 已无集合操作 | 文案清理(行为正确) |
| 9 | static 模式生产驱动 | `create_mp_eplb_driver` 对 static 返回 None | 需要时在 driver 加 load-time `run_static_once()` 分支 |
| 10 | E8M0/U8 别名(vq2a8_config + format) | **未提交** | 老 attn 对齐导出的加载兼容;与 E8M0 标注问题同源 |
| 11 | hash 层 | 按 C5 排除,白名单过滤在接线层实现 | 不变 |
| 12 | perf 产物归档缺口 | v1–v3 的 torch profiler trace、**D 侧 serve 日志(含逐 cycle 负载观测)**均未随编排归档;v4 仅 SUMMARY 汇总,逐请求明细未留存。§9 的 1.15× 热点 / 8–28 moves 只有汇总结论,per-cycle 负载序列(top5_experts/rank_loads 时间演化)不可复原 | 复现需重跑;两条链路均已补齐(2026-11-23,未实测):①日志落档——`run_eplb_perf_gsm8k.sh` 归档 proxy 快照 + `mp_eplb_cycles.log` 逐 cycle 提取 + `mp_eplb_load_summary.txt` 汇总 + 缺失守门;②profiling——serve 脚本新增 `PROF_DIR_P/PROF_DIR_D/PROF_WITH_STACK` 可选插槽(注入 `--profiler-config`,不设零开销),perf 编排 `EPLB_PERF_PROF=1` 外部开启(压测窗口 start/stop + trace 落 `profiling/{P,D}` + 空守门) |

**当前已交付并真机验证**:算法层全部逻辑 + 异步 plan-only 慢环在生产 PD 流量稳定运行;真实搬运执行链经 16 轮 bring-up 全线打通(字节落位、4 rank 一致、恒等 remap 下对话 48/48),剩余验证=迁移触发后的正确性门与三组 profiling 采集(编排脚本就绪,见 §12.2)。

另注:异步 worker 的 local→global 负载翻译**已改按存活放置散射**(11-25):环形窗口先按 mirror 把本地槽计数散射到逻辑专家列再 all_reduce,迁移后记账不漂;线性位置补零仅作 mirror 缺失时的回退。

---

## 12. 真实搬运 bring-up 修复台账与最终验证(2026-11-23 ~ 11-27)

> 真机迭代三阶段:①11-23 8 卡 PD 三轮(commit `e02750e73`)→ ②11-24 后四卡单实例十二轮(`c2a0a147e`)→ ③11-25 全天(上午等卡期完成正确性前置 `33c3c4fc8`,下午 8 卡 PD 六轮 `7621e4570`+`f3ee2be19`)。累计 **16 个真机 bug**,全部修复并配回归测试(CPU 47→74)。11-26 会话恢复后无新修复。

### 12.1 Bug 台账

| # | 日期/形态 | 真机症状 | 根因 | 修复 |
| --- | --- | --- | --- | --- |
| A | 11-23 PD R2 | `Group ... is not registered`×4 | `get_ep_group()` 返回 vllm GroupCoordinator,`dist.P2POp` 要 torch ProcessGroup | 取 `.device_group` |
| B | 11-23 PD R2 | `Previous layer commit still in flight`×188 级联 | issue/wait 失败楔死状态机于 READY/TRANSFERRING | 失败即回退 WAITING,该层 move 丢弃不级联 |
| C | 11-23 PD R3 | irecv 拿到 None tensor(TypeError) | mxfp4 bundle 无 row_scale 字段 → split-entry staging 池索引错位 | 每(move,投影)单一全量 entry(weight+table+row_scale) |
| — | 11-23 PD R1 | applied=0,moves 全被容量守门丢(1215 次) | `n_stage=2` 被当 staging 容量,1 move 需 4 entry | 容量=entry 数,controller 传 `max(4, 2×n_stage)`;池跨层共享 |
| D | 11-24 单机 R1 | install 时 `'NoneType' has no attribute 'items'` | SWAP 的 dst rank 从未生成 expert_id 的 recv → 池未绑定 | ops 按 rank 完全对称(收发两端配对,测试锁定) |
| E/G | 11-24 单机 R2-3 | `w2/mxfp4 slot N disagrees with w13`(swap/fill/evict) | placement 变更假定两投影同槽同类型 | **重写为 bank 真实模型**:单槽索引/每投影类型表/固定槽位 (w13,w2) 类型对/四表皆空=空位;不兼容 move 抛 ValueError 记 skipped |
| F | 11-24 单机 R2 | `aclnnInplaceCopy 107001`(install 拷贝形状不匹配) | w2 类型镜像 w13,而真权重 w13-mxfp4 仅 4 个、w2-mxfp4 61 个(逐投影集合不同) | 类型表 per-projection |
| F2 | 11-24 单机 R4 | 同上仍现 | **43 层有 43 个不同 (w13,w2) 类型集合**,layer0 代表全层错误 | 类型表 per-layer,ground truth 取加载 inventory(`layer.vq2a8_quant_types`),experts.json 仅兜底 |
| H | 11-24 单机 R5 | 全请求超时挂死(shm 广播超时、util=0) | 兼容判定用本 rank layout → 各 rank 结论分歧 → 单边跳过 → P2P 不配对 → wait 楔死 + drain 阻塞 decode | 判定改为全局确定性(全局类型表+线性算术,后改位图) |
| I | 11-24 单机 R4 | 同 107001 | 外来专家不在本 rank `_global_of` → recv 定尺寸回退池类型 → 不对称 w2 缓冲错尺寸 | slicer 注入全局 type_getter |
| J | 11-24 单机 R6 | 同 107001 | staging 池增长重绑换掉缓冲,而 decode 侧 drain 滞后持有旧代数据 | 池分代,install 锁定 commit 时捕获的代 |
| K | 11-24 单机 R7-9 | `incorrect dimension 8388608` | 池 entry 按 element-wise max 定尺寸,vq2 move 的缓冲可为槽区 2 倍 | install 按槽尺寸拷贝前缀(underrun 守卫) |
| **结构** | 11-25 上午(等卡) | (前置审查发现) | move 只在**一个层**执行(`index % 43` 轮转),镜像与 42 个 bank 自相矛盾;且各 rank 独立规划分歧(R3 挂死根因);路由未接 #5 | ①units:每 move × 全部 43 层交错摊销 ②全局窗口 all_reduce(散射到逻辑专家列后求和) ③**log2phy 路由重映射**:D 侧挂恒等张量,周期完全落位后按 mirror 重建,`topk_ids=log2phy[topk_ids]` 重定址;swap 改单调用完整交换 |
| L | 11-25 PD R1 | 启动 profile run 即 `aclnnMoeInitRoutingV3 107001` | remap gather 把 topk_ids 拓宽为 int64,内核拒收 | cast 回 router 原 dtype |
| M | 11-25 PD R2 | `swap byte-incompatible` 穿透 worker(192 窗丢弃) | planner 直接在候选上调 swap(),字节兼容 ValueError 无人接 | planner 跳过并按对拉黑(banned per plan run) |
| N | 11-25 PD R3 | `send op for absent expert N` | 全层 units 下共享 mirror 首个 unit 后已更新,后续 unit 源槽查找落空 | P2POp 携带 move 解析出的 src_slot;mirror 仅在 move 的**最后一个 unit** 变更(冻结 ExpertMove 用 _MoveCarrier 影子) |
| O | 11-25 PD R4 | `install underrun`(槽区 4M vs staged 2M)w2 | bank 槽 i 装的是 **inventory 序**的第 i 个专家(`global_ids[i]`≠`start+i`),driver 还曾 `sorted()` 该映射 | 先改:保留 inventory 序 + 导出全量 inventory;**O-2 终修:槽位类型 ground truth 直接读 bank 精度位图**(`gate_w4`/`down_w4`,逐槽 1 bit,打包时写死)——本 rank 读位图 + EP all_gather 全 rank 确定性共享;layout 偏移按位图推导。underrun 改为响亮跳过不杀服 |

### 12.2 验证状态(截至 11-26)

| 已证 | 未证(中断点) |
| --- | --- |
| 恒等 remap 阶段 **48/48 对话全对**、服务存活(11-25 15:0x) | 迁移触发后的对话正确性门(64 条负载驱动 → verify_conv) |
| 迁移真实执行:cycle applied=22(11-25 15:21,4 rank 一致) | 位图版(O-2)起服后 16:01 干净存活 3 分钟,**负载未驱动即被会话切断** |
| 位图版起服干净:driver created + remap armed,无 validity/107001 | profiling 采集(dynamic/off/uniform 三组)全部未执行 |

### 12.3 楔死根因确认与修复验证(2026-11-27 下午)

**根因坐实**:上午对照实验(off 全绿 / 两 EPLB 组楔死 / dynamic 楔死时迁移数为零)锁定常开的私有流 device all_reduce;根因 = **DP 非锁步下,各 rank 在共享 HCCL 通信子上与 decode 图内 all2all 的发出顺序错配 → 集合配对互等 → decode 流卡死**(上游是锁步 SPMD 故同形态不挂;v2 时代 all_gather error 4 为同类前科)。

**修复(458bbc89b)**:窗口聚合改走 **gloo 控制面**(基线 `collect_global_load_stats` 纪律)——私有流仅做本地窗口 D2H,CPU pinned 上散射 + cpu_group all_reduce,HCCL 只留给确定性同序的迁移 P2P。

**验证结果(17:0x,全部通过)**:

| 项 | 结果 |
| --- | --- |
| 楔死负载复现 | dynamic 同负载 rc=0 ×2 轮 + uniform rc=0 ×2 轮,全程零 hang(上午 4 分钟内必挂) |
| 对话正确性 | dynamic 32/32;**uniform 迁移真实执行(cycle=3 逐层 50 units applied)后 32/32,再压一轮负载后 16/16**——迁移前后全对 |
| 服务存活 | 五轮负载 + 三轮验证 + profiling 采集全程 alive |
| 异常计数 | flush 失败 0 / underrun 0 / validity 0 |
| profiling | uniform 健康态采集:P=1282 + **D=14580**(18G,双侧齐全) |
| 遗留 | dynamic 的 planner 出 3 swap/周期全被字节门拦(30 skips)——**planner 尚非类型感知**,选型时不知目标槽类型;uniform 可迁移印证门与执行链正确 |

产物:`output/eplb_pd8_eplb_1125/{off,uniform_migrated,dynamic_migrated}/`(三组完整 profiling:P+D 双侧各 1.2k/13~14k 文件,17~18G/组;dynamic_migrated 含类型感知 planner 后的 50 层真实迁移 + 迁移前后对话全对)。另:类型感知 planner(`d266eddf2`,swap/fill 候选先过槽位类型对)使 dynamic 在同负载下从"3 swap/周期全被拦"变为真实迁移,验证序列与 gloo 修复轮相同(rc=0 ×2 载、迁移后 32/32+8/8、零异常)。原始日志:`pd.log`(11-25 全天 16 轮现场)、`output/eplb_migrate_bringup_1124/`(11-23/24 现场)、`output/eplb_single_debug_1125/`(11-24 单机 12 轮)。

### 12.4 端到端闭合与三组采集(2026-11-27 17:31,最终)

**验证链(每步真机通过)**:

| 步骤 | dynamic(混精感知) | uniform(标准) | off(基线) |
| --- | --- | --- | --- |
| 楔死负载复现 | rc=0 ×2 轮,零 hang | rc=0 ×2 轮 | rc=0(对照) |
| 真实迁移 | **50 units applied**(类型感知后;修复前 30 skip/0 applied) | 50 units applied | — |
| 迁移后对话 | **32/32 + 8/8** | 32/32 + 16/16 | 8/8 |
| profiling | P=1304 + D=14086(18G) | P=1282 + D=14580(18G) | P=1244 + D=13830(17G) |

**三项收尾提交**:楔死根因修复 `458bbc89b`(gloo 控制面)、类型感知 planner `d266eddf2`(swap/fill 候选过滤)、文档 `fd6fed5ce`。CPU 测试 78 绿。

**性能数据基础(待分析)**:三组同负载(GSM8K 64 条)同口径、双侧完整、均在"迁移真实发生 + 服务健康"状态下采集——可做 ①off↔EPLB 开销对比(记账+搬运成本)、②dynamic↔uniform 混精感知差异两维分析。off 基线 TPOT 27.9ms(59s/64 条)。

**剩余边界**(非阻塞,见 §11):#3 spare 容量(R=0 swap-only 规避中)、#5 深化(combine expert_map)、#6 快环 SplitTable、#7 dispatch validity、UNSAFE 门摘除(输出正确性已验,摘门需 #3/#5 完成以支持非 swap 场景)。

---

## 13. 双模迁移:swap(R=0)+ 冗余复制(R>0)

> 提交 `95700d8b7`(2026-11-28)。复用 `EPLB_OPTIONS` 的 `R_vq2`/`R_mx4` 作为模式开关——R=0 保持当前 swap-only 行为(零变化),R>0 启用冗余专家复制(fill/evict + swap 共存)。

### 13.1 开关用法

```bash
# swap-only(当前默认, 行为不变):
EPLB_OPTIONS='{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'

# 冗余复制模式(每 rank N 个 vq2 spare + M 个 mxfp4 spare):
EPLB_OPTIONS='{"K":8,"R_vq2":4,"R_mx4":2,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'
```

R 值含义:**每种量化类型的全局冗余专家数**(除以 ep_size 得每 rank spare 槽数)。如 `R_vq2=4, ep=4` → 每 rank 1 个 vq2 spare 槽。

### 13.2 四层改动

| 层 | 文件 | 改动 |
| --- | --- | --- |
| **Bank 布局** | `vq2a8_gs32_full_ffn_layout.py` | `build_full_ffn_bank` 支持尾追 spare(-1 哨兵):打包为 first_live 字节副本(安全占位),导出 `spare_indices` frozenset;`validate` 允许尾部 -1 |
| **GS32 算子层** | `vq2a8_gs32.py` | `GS32ExpertWeights` 记录 `full_ffn_spare_indices`;expert_ids 已带安全占位(内核路由元数据合法) |
| **log2phy 路由** | `eplb_mp_driver.py` | `_rebuild_routing_remap` 升级:单副本=双射(不变),多副本=**rank 感知轮转** `(rank + expert) % count`(DeepInfer 公式)——各 rank 取不同物理槽,token 分摊到副本 |
| **窗口散射** | `eplb_mp_driver.py` | `index_copy_` → `index_add_`:同一逻辑专家的多副本行数**求和聚合**到该专家的全局负载 |

### 13.3 两种 move 的执行(共用现有链)

```
swap(R=0 或 R>0 都会产生):
  prepare → P2P 双向(热走冷来) → install → log2phy 更新

fill(R>0 才有):
  prepare → P2P 单向(主副本→spare 槽) → install(写 spare 字节) → log2phy 增加 1 个映射

evict(R>0 撤回副本):
  prepare(无 P2P) → mirror 清除 → log2phy 减少 1 个映射
```

ReplicaAllocator(Stage A)在 `cycle % replica_replan_every == 0` 时基于负载贪心分配/撤回副本;TCSB(Stage B)继续处理 swap。两种 move 混入同一 units 序列,共用 P2P + staging + drain 执行链。

### 13.4 内核问题澄清

**GS32 算子本身支持 count=0 组**——79450ab65 提交信息明确:"not count=0 per se (normal batches already produce many count=0 groups without issues)"。真正的问题是 spare 槽填 -1 哨兵破坏了路由元数据的递增不变量。修复方案(已恢复):spare 槽填 first_live 专家 ID 作为安全占位,位置用 `spare_indices` frozenset 跟踪。

### 13.5 与 swap-only 的行为差异

| | R=0(swap-only) | R>0(replica) |
| --- | --- | --- |
| bank 槽数 | = 逻辑数/ep(精确) | = (逻辑+冗余)/ep(spare 尾槽) |
| 权重显存 | 精确占用 | 多 R/ep 个槽(~0.7G/副本) |
| log2phy | 双射(1→1) | 轮转表(1→N) |
| 热点处理 | 交换到冷槽(数量不变) | **复制到 spare**(可有多副本) |
| token 分流 | 无 | rank 感知轮转(热点吞吐 × 副本数) |
| 负载聚合 | 每槽独立 | 多副本 index_add_ 求和 |
| 收益上限 | rank 均衡(max/mean 约束) | 突破单专家物理上限 |

### 13.6 真机验证清单(待执行)

1. `R_vq2=4` 起服(带 `EPLB_MIGRATE=1 EPLB_MIGRATE_UNSAFE=1`)→ 32 条触发负载
2. 预期日志同时出现 `fill` 和 `swap` 两种 move;
3. fill 后 mirror 有多副本 → log2phy 轮转生效 → 迁移后 verify_conv 正确性门;
4. 对比 R=0/R>0 的 TPOT(副本分担热点的收益 vs 多一份权重的内存开销);
5. 撤回(evict)验证:降低某专家负载 → 下一周期 ReplicaAllocator 撤回副本 → spare 恢复占位。
