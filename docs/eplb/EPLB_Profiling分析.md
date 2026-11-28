# EPLB Profiling 深度分析报告

> 数据源: `output/eplb_pd8_eplb_1125/dynamic_migrated/` + `off/`(D rank 0, batch 8, ~65s, 2026-11-27 采集)
> 解析工具: `torch_npu.profiler.analyse` + 自定义流式解析(46万/110万 Dequeue 事件)
> 关联优化: `3e8f8add` Level-1(ring accumulate) + Level-2(fused op)

---

## 目录

1. [数据源与解析方法](#1-数据源与解析方法)
2. [EPLB 各阶段设备算子耗时](#2-eplb-各阶段设备算子耗时)
3. [off vs dynamic 逐阶段对比](#3-off-vs-dynamic-逐阶段对比)
4. [TPOT 增量归因分析](#4-tpot-增量归因分析)
5. [单个 decode step 的实际算子序列](#5-单个-decode-step-的实际算子序列)
6. [Ring 记账每步开销精算](#6-ring-记账每步开销精算)
7. [层次优化方案与实施状态](#7-层次优化方案与实施状态)

---

## 1. 数据源与解析方法

| 项 | 说明 |
| --- | --- |
| 数据 | `eplb_pd8_eplb_1125/{dynamic_migrated,off}/profiling/D/dp0*/ASCEND_PROFILER_output/trace_view.json` |
| 大小 | dynamic 544MB, off ~500MB |
| 事件数 | dynamic 463,794 X 事件(过滤后 207,985 Dequeue);off 1,109,658(含 aten::/gloo:: host 侧事件, 过滤后 267,150 Dequeue) |
| 解析 | `torch_npu.profiler.analyse` → `trace_view.json` → 自定义流式解析(逐事件提取) → 分类归类 |

### 事件格式

```
Dequeue@aclnnInplaceCopy  ts=1795771618094083.610  dur=5.04  tid=1976802
      ↑                        ↑                          ↑         ↑
   设备实际执行          相对时间戳(μs)             持续时间    stream ID
```

### 分类规则

```python
def classify(name):
    if "InplaceZero" in name:    return "EPLB:ring_zero"      # counters.zero_()
    if "FillScalar" in name:      return "EPLB:ring_fill"      # window.copy_
    if "Gather" in name:         return "EPLB:log2phy"        # log2phy[topk_ids]
    if "Remainder" in name:      return "EPLB:counted_apply"   # group_list 差分
    if "device_to_host" in name: return "EPLB:d2h"             # 窗口 D2H
    if "InplaceCopy" in name:    return "main:graph_copy"
    if "MixedQuant" in name:     return "main:moe_compute"
    if "Index" in name:          return "main:route_index"
    if "record_event" in name:    return "main:stream_sync"
    if "host_to_device" in name: return "main:h2d"
    ...
```

---

## 2. EPLB 各阶段设备算子耗时

### dynamic 组(D rank 0, 52.6s 窗口, ~1794 步)

| 阶段 | 次数 | 总耗时 | avg(μs) | 每步(μs) | 执行流 |
| --- | --- | --- | --- | --- | --- |
| main:graph_copy | 49,967 | 569.8ms | 11.4 | 317.6 | decode(图内) |
| EPLB:ring_fill | 25,125 | 180.0ms | 7.2 | 100.4 | decode(图内) |
| main:h2d | 34,554 | 272.4ms | 7.9 | 151.8 | decode |
| main:stream_sync | 14,890 | 61.9ms | 4.2 | 57.3 | decode |
| main:route_index | 6,365 | 92.7ms | 14.6 | 51.7 | decode(图内) |
| main:sampling | 4,600 | 47.7ms | ~10 | 47.7 | decode |
| main:moe_compute | 5,409 | 83.1ms | 15.4 | 46.3 | decode(图内) |
| EPLB:ring_zero | 9,247 | 75.5ms | 8.2 | 42.1 | decode(图内) |
| main:kv_zero | 1,990 | 16.5ms | 8.2 | 16.5 | decode |
| EPLB:log2phy | 7,212 | 56.0ms | 7.8 | 31.2 | decode(图内) |
| EPLB:counted_apply | 7,212 | 50.2ms | 7.0 | 28.0 | decode(图内) |
| EPLB:d2h | 2,758 | 36.8ms | 13.3 | 20.5 | 私有流 |
| **设备总计** | **207,985** | | | **1,045** | |

### Stream 分布

| Stream | 事件数 | 设备占用 | 说明 |
| --- | --- | --- | --- |
| tid=1974381(decode) | 255,809 | 0.781s / 64.7s = **1.2%** | 图回放 + 记账 + install |
| tid=1976802(通信) | 207,985 | 1.875s / 64.7s = **2.9%** | P2P + 拷贝(已掩盖) |

---

## 3. off vs dynamic 逐阶段对比

### 归一化(每步平均, 统一 Dequeue-only 口径)

| 阶段 | dyn μs/步 | off μs/步 | 增量 | 说明 |
| --- | --- | --- | --- | --- |
| main:graph_copy | 317.6 | 275.0 | **+42.6** | EPLB 开启后图内 copy 增多 |
| EPLB:ring_zero | 42.1 | 20.6 | **+21.5** | EPLB 独有(0 侧 20.6 来自图内 fill) |
| EPLB:ring_fill | 100.4 | 88.8 | **+11.6** | 两侧都有 fill(框架用), EPLB 额外增加 |
| EPLB:counted_apply | 28.0 | 23.8 | **+4.2** | 图内 diff(差分) |
| EPLB:log2phy | 31.2 | 27.3 | **+4.0** | 图内 gather |
| EPLB:d2h | 20.5 | 22.8 | -2.3 | 私有流(已掩盖) |
| main:h2d | 151.8 | 164.5 | -12.7 | EPLB 减少了部分 H2D |
| **设备执行合计** | **1,045.1** | **942.6** | **+102.5** | |

---

## 4. TPOT 增量归因分析

### 总量

```
off TPOT:    27.9 ms
dyn TPOT:    29.3 ms  (+1.4ms, +5.0%)
```

### 归因分解

| 来源 | μs/步 | 占 1400μs | 可优化性 |
| --- | --- | --- | --- |
| **设备算子增量** | +103 | 7.3% | 层次 1+2 可消大部分 |
| **流水线/调度影响** | +1,297 | **92.7%** | 层次 2 的主要目标 |
| **合计** | **+1,400** | 100% | — |

### 流水线影响的根源

**不是算子本身慢, 而是图内插入点打断 NPU 流水线**:

| 插入来源 | 算子/层 | 图内插入点/步 | 影响 |
| --- | --- | --- | --- |
| counted_apply | 3~4 个/层 | **129~172** | 管道 drain→refill |
| log2phy gather | 1 个/层 | **43** | 同上 |
| ring_fill + zero | 2 个/步尾 | 2(但占 decode 流队尾) | 延迟下一步回放启动 |

---

## 5. 单个 decode step 的实际算子序列

### Profiling 还原(29.3ms 步, 205 个 Dequeue 事件, 取前~7ms)

```
+   24μs  _temperature_kernel               ← 采样
+  312μs  aclnnInplaceFillScalar            ★ EPLB ring fill(7μs)
+  508μs  record_event                       ← 流同步
+  605μs  acl_memcpy_device_to_host         ★ EPLB D2H(17μs)
+ 1479μs  aclnnInplaceZero                 ★ EPLB ring zero(11μs)
+ 1600μs  acl_memcpy_host_to_device         ← H2D(×16, 依次)
+ 4090μs  aclnnInplaceZero                ★ EPLB ring zero(第二层开始)
+ 4880μs  aclnnGather ×4                    ★ EPLB log2phy(7.8μs each)
+ 5083μs  aclnnInplaceCopy                  ← 图内 copy
+ 5104μs  aclnnInplaceFillScalar            ★ EPLB ring fill
+ 5268μs  aclnnRemainderTensorScalar        ★ EPLB counted_apply
+ 5422μs  aclnnMixedQuant                    ← MoE 计算
+ 5461μs  aclnnInplaceCopy                  ← 图内 copy
+ 5511μs  aclnnRemainderTensorScalar        ★ EPLB counted_apply
+ 5600μs  aclnnQuantLightningIndexerV2      ← 路由元数据
+ 5749μs  aclnnInplaceFillScalar            ★ EPLB ring fill
+ 5814μs  aclnnRemainderTensorScalar        ★ EPLB counted_apply
+ 6195μs  aclnnMixedQuant                    ← 下一层 MoE
+ 6366μs  aclnnInplaceFillScalar            ★ EPLB ring fill
+ 6516μs  aclnnMixedQuant                    ← MoE
+ 6676μs  aclnnInplaceFillScalar            ★ EPLB ring fill
...
+29568μs  acl_memcpy_device_to_host         ★ 下一窗口 D2H
+33198μs  aclnnInplaceZero                 ★ ring zero
+34046μs  aclnnGather ×4                     ★ log2phy(下一图)
```

**直观可见**: EPLB 算子(★)穿插在主流程(copy/MoE)之间, 是流水线打断的来源。

---

## 6. Ring 记账每步开销精算

| 算子 | 次数(dyn) | avg μs | ~次/步 | μs/步 | 代码 |
| --- | --- | --- | --- | --- | --- |
| aclnnInplaceZero | 9,247 | 8.2 | 4 | 33 | counters.zero_() 图内 |
| aclnnInplaceFillScalar | 25,125 | 7.2 | 11 | 78 | window[i].copy_ + 框架 fill |
| aclnnGather | 7,212 | 7.8 | 3 | 24 | log2phy[topk_ids] |
| aclnnRemainder | 7,212 | 7.0 | 3 | 21 | counted_apply 差分 |
| acl_memcpy D2H | 2,758 | 13.3 | 1.2 | 16 | 窗口边界 |
| **合计** | 51K | | | **~172** | **≈0.6% TPOT** |

---

## 7. 层次优化方案与实施状态

### 层次 1: Ring 累计模式(✅ 已实施, `3e8f8add`)

| 项 | 说明 |
| --- | --- |
| 出发点 | 每步 `window[i].copy_(counters) + counters.zero_()` 占据 decode 流队尾 |
| 方案 | 计数器图内 add_ 直接累加 43 步, 只在窗口边界快照+清零一次 |
| 收益 | 消除 42/43 的步尾 ring ops + 调度间隙 |
| 代价 | 丢失逐步快照; launches 用 heat_steps 近似 |

### 层次 2: 融合记账算子(✅ 已实施, `3e8f8add`)
| 项 | 说明 |
| --- | --- |
| 出发点 | counted_apply 在图内插入 3~4 个 python 核 × 43 层 = 129~172 个插入点/步 |
| 方案 | 用基线已有的 `ascend_eplb_record_expert_tokens` 融合核替代(1 个 Triton 核/层) |
| 收益 | 图内插入点 129~172 → 43; 消除中间张量分配 |
| 开关 | `MP_EPLB_FUSED_ACCOUNTING=1`(默认开) |

### 层次 3: expert_map 原生路由(未实施)

| 项 | 说明 |
| --- | --- |
| 出发点 | `topk_ids = log2phy[topk_ids]` 在图内 43 层各 1 个 gather |
| 方案 | 更新路由表使 gate 输出直接为物理 ID(基线 update_expert_map 机制) |
| 收益 | 消除 43 个图内 gather; 与基线合流 |
| 状态 | 未实施 |

### 预期收益汇总

| 优化 | 消除设备 μs/步 | 消除插入点 | 状态 |
| --- | --- | --- | --- |
| ① ring 累计 | ~15 | 2/步→2/43步 | ✅ |
| ② 融合算子 | ~4+ | 129~172→43 | ✅ |
| ③ expert_map | ~4 | 43→0 | 未实施 |
| 三项合计 | ~23+ | **大量流水线影响** | — |
