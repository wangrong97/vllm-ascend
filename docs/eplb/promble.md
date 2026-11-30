# 混精 EPLB 路径 B（冗余专家复制）问题台账

> 记录 2026-11-28 ~ 11-30 bring-up 过程中遇到的全部问题、根因、修复与遗留项。
> 按发现顺序编号，格式：症状 → 根因 → 修复（提交号）→ 状态。

---

## 已修复（11 道墙）

### 墙 1：bank 无 spare 尾槽

| | |
|---|---|
| **症状** | fill 提案目标 slot ≥ bank 容量，IndexError |
| **根因** | `build_full_ffn_bank` 不接受 spare 哨兵（-1/-2）；打包时 spare 无槽位 |
| **修复** | 类型化哨兵打包：-1=vq2 spare、-2=mxfp4 spare，追加在 live 前缀后（顺序匹配 `BankSlotTable.create`）；同型 donor 字节副本；无同型 live 时零占位 |
| **提交** | `3b72c7b77` |
| **状态** | ✅ |

### 墙 2：dispatch group_list 宽度不随容量扩展

| | |
|---|---|
| **症状** | `GS32 group_list must have an integer count/prefix for every logical expert` |
| **根因** | `moe_config.num_local_experts` 停留在 live 数（64），dispatch 按此产 group_list，但 bank 已扩展到 70 槽 |
| **修复** | `_extend_moe_config_with_mp_eplb_spares()` 在 `AscendRoutedExperts.__init__` 前扩展 `num_local_experts += spares`，同时设 `global_redundant_expert_num` |
| **提交** | `fee158a53` |
| **状态** | ✅ |

### 墙 3：placement 拒绝冗余

| | |
|---|---|
| **症状** | `GS32 requires consistent linear EP placement ... and no redundancy` |
| **根因** | `gs32_expert_placement` 硬校验 `local_count == global_count // ep_size`，拒绝任何超出 live 的容量 |
| **修复** | 放行 `local_capacity ∈ {live, live + spare_budget}`；区间数学仍用 live 数 |
| **提交** | `835ab1261` |
| **状态** | ✅ |

### 墙 4：内核 expert_end > expert_num

| | |
|---|---|
| **症状** | `EZ0024: Parameter expert_end of MoeInitRoutingV3 has incorrect value 264. It should be <= expert_num(256)` |
| **根因** | dispatch 的 per-rank active range 用容量算（264），但 `expert_num` 未随冗余扩展（256） |
| **修复** | 容量分块物理空间：`global_redundant_expert_num = spares × ep_size`；初始 log2phy 为容量分块映射 |
| **提交** | `f30deb622` |
| **状态** | ✅ |

### 墙 5：全局 spare 数差 ep_size 因子

| | |
|---|---|
| **症状** | `expert_num(262)` — 只加了每 rank spare（6），没乘 ep_size |
| **根因** | `cfg.global_redundant_expert_num = spares`（应为 `spares × ep_size = 24`） |
| **修复** | 乘以 ep_size；`AscendRoutedExperts.__init__` 从扩展后 config 读回模块属性 |
| **提交** | `2bff14333`（合并在多修复中） |
| **状态** | ✅ |

### 墙 6：spare 占位 ID 破坏路由元数据（43/43 validity）

| | |
|---|---|
| **症状** | 所有 43 层 `Quantized expert forward failed validity checks`，首个真实请求触发 |
| **根因** | spare 占位 ID 复用 `last_live`（重复 6 次），破坏 `expert_ids` 严格递增不变量 → 每层分组计算全损坏 |
| **修复** | 合成唯一递增 ID（`live_count` 起编号），保持有序唯一 |
| **提交** | `2bff14333` |
| **状态** | ✅ |

### 墙 7：log2phy 初始映射撞块

| | |
|---|---|
| **症状** | rank1 的逻辑 ID 映射到 rank0 的容量块内 |
| **根因** | 初始 remap 为 identity（`arange`），但物理空间已改为容量分块 `[rank×cap, (rank+1)×cap)` |
| **修复** | 初始 remap 改为容量分块映射：`logical e → (e // live) × cap + (e % live)` |
| **提交** | `f30deb622` |
| **状态** | ✅ |

### 墙 8：metadata kernel 往返校验失败（logical_slots=-1）

| | |
|---|---|
| **症状** | `_prefill_metadata_kernel` 的 `back_slot == physical` 校验失败（spare 合成 ID 的 logical_slots 未写入） |
| **根因** | `full_ffn_logical_slots` 只写 live 位，spare 合成 ID 位置为 -1 → 往返 `logical_slots[expert_ids[j]] ≠ j` |
| **修复** | 为合成 spare ID 也写 `logical_slots[synthetic_id] = spare_slot` |
| **提交** | `5499fa7c7` |
| **状态** | ✅ |

### 墙 9：controller num_experts 用物理容量（280）而非逻辑数（256）

| | |
|---|---|
| **症状** | planner 提案 `dst_slot=70`，超出 bank 70 槽（0-69）；724 次 fill 全部被 `_bank_slot_exists` 拦截 |
| **根因** | `MPRuntime.__init__` 传 `first.num_experts × ep_size = 70×4=280` 给 controller → controller 算 `local_count=70`（应 64）→ placement 表 76 槽（应 70）→ spare 起始索引 70（应 64） |
| **修复** | 减去每 rank spare 再乘 ep_size：`(70 - 6) × 4 = 256` |
| **提交** | `def8d1a62` |
| **状态** | ✅ |
| **发现方式** | planner debug 日志 `table_len=76 free=[70,71,72,73]` 一眼定位 |

### 墙 10：scatter 尺寸不匹配（index_add_ 64 vs 70）

| | |
|---|---|
| **症状** | `index_add_(): Number of indices (64) should be equal to source.size(dim): (70)` — async flush worker 持续失败，controller 收不到任何窗口 |
| **根因** | ring 计数器张量宽 70 槽（物理容量），但 scatter index 只覆盖 64 live 槽（controller 修复后用逻辑数） |
| **修复** | 截断源张量到 scatter index 长度：`local_cpu[..., :columns.numel()]` |
| **提交** | `442f46e36` |
| **状态** | ✅ |

### 墙 11：ring 双缓冲窗口丢弃

| | |
|---|---|
| **症状** | `ring window 1 still in flight at boundary; dropping one heat window` — controller 只推进到 layer 1，PHASE_MIGRATE 43 层无法完成 |
| **根因** | 双缓冲只有 2 个窗口；gloo all_reduce 偶发慢/断（2 次连接关闭）→ worker 处理不过来 → 下一个边界到来时两个 buffer 都忙 → 窗口丢弃 → controller 缺步骤 |
| **修复** | 三缓冲（`range(3)`）；`_RingFlushState.step()` 改为模数轮转 `(active+1) % num_windows` |
| **提交** | `f43052c0a` |
| **状态** | ✅（待真机验证） |

---

## 已验证能力（300 题测试，2026-11-30）

| 能力 | 状态 | 证据 |
|---|---|---|
| bank spare 加载 | ✅ | `bank carries 6 spare tail slot(s) (total 70 slots)` |
| serve 就绪 | ✅ | dummy run + 图捕获通过，无 validity 错误 |
| fill 搬运真实执行 | ✅ | `layer=0 applied=1`、`layer=1 applied=1`（DP1+DP3 各 2 条） |
| fill 后对话正确 | ✅ | `FINAL: 8/8 correct` |
| 类型拦截 | ✅ 零拦截 | num_experts 修复后 slot 索引正确，类型匹配通过 |
| planner 提案 | ✅ | `moves=11`（rank 失衡 30% → ReplicaAllocator 正常响应） |
| PHASE_MIGRATE 全层完成 | ❌ | 停在 layer 1（墙 11，三缓冲修复后待验证） |
| token 分流（rotation） | ❌ | 需 cycle 完成 + remap 重建后才激活 |

---

## 遗留问题

### 非对称类型专家无法复制（架构约束）

| | |
|---|---|
| **描述** | 热专家在约 20-30% 的层上是非对称类型 `(vq2, mxfp4)` 或 `(mxfp4, vq2)`，两个投影的字节宽度不同。当前 spare 槽只支持对称类型 `(vq,vq)` 或 `(mx,mx)`，非对称专家**永远无法填入任何 spare** |
| **影响** | expert 221 有 14/43 层是非对称——这些层的冗余复制不可用 |
| **原因** | bank 的字节区域按槽的 `slot_types` 焊死宽度；非对称专家的两个投影需要不同宽度，放不进对称槽 |
| **解决方案** | P2：支持非对称 spare 槽 `(vq2, mxfp4)` 和 `(mxfp4, vq2)`，bank builder 逐投影独立设定宽度 |

### 全局共享 placement vs 逐层独立（架构改进）

| | |
|---|---|
| **描述** | 当前 controller 用一张全局 placement 表（所有 43 层共享），`type_of` 用 layer 0 代表。基线 EPLB 是逐层独立的 |
| **影响** | 同一批 fill 套所有层（多数层浪费）；类型判断在非 layer-0 层错误 |
| **解决方案** | P0：逐层 `dict[layer, dict[rank, BankSlotTable]]`，逐层独立选择热点、匹配类型。设计文档：`per_layer_replica_design.md`（`e75263d11`） |
| **D2D 传输量** | 逐层 1-2 GB vs 全局 8-16 GB（8× 减少） |

### gloo all_reduce 可靠性

| | |
|---|---|
| **描述** | 控制面 gloo TCP 连接偶发关闭（每 300 题压测约 2 次），导致 async flush worker 丢窗口 |
| **影响** | 三缓冲可容忍偶发，但频繁断连仍会退化 |
| **解决方案** | P1：gloo all_reduce 加重试逻辑（连接关闭时重连） |

### scatter 只覆盖 live 槽

| | |
|---|---|
| **描述** | 窗口 scatter（`live_scatter_index`）只映射 64 live 槽的计数到全局窗口；spare 槽的流量（fill 后副本接收的 token）不进负载视图 |
| **影响** | planner 看不到副本上的流量，可能低估计副本专家的负载 |
| **解决方案** | P2：扩展 scatter 到全槽（spare 槽的计数映射到其居住逻辑专家的全局列） |
