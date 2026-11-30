# 逐层独立冗余专家复制 — 算法设计

> 目标：替代当前"全局共享 placement"架构，让每层独立选择热点专家做冗余复制。
> 解决：类型异构层无法 fill（724 次拦截）+ 全局方案在多数层浪费传输带宽。

---

## 1. 架构对比

### 当前（全局共享）

```
Controller
  ├── placement: dict[rank, BankSlotTable]        ← 一张表管 43 层
  ├── type_of: 全局表（layer 0 代表）               ← 多数层类型判断错误
  ├── ReplicaAllocator: 全局选热点 → 同一批专家填所有层
  └── TCSBPlanner: 全局 rank 均衡 → 同一方案套所有层
```

### 目标（逐层独立）

```
Controller
  ├── placements: dict[layer, dict[rank, BankSlotTable]]  ← 每层独立
  ├── type_tables: dict[layer, per_layer_types]             ← 逐层真实类型
  ├── for layer in 0..42:
  │     ├── ReplicaAllocator: 本层热点 → 只填本层匹配的 spare
  │     └── TCSBPlanner: 本层 rank 均衡 → 只搬本层需要搬的
  └── 输出: dict[layer, list[ExpertMove]]                   ← 逐层独立方案
```

---

## 2. 核心算法

### 2.1 逐层热点选择与类型匹配

```python
def plan_layer_replicas(
    layer_idx: int,
    layer_loads: dict[int, float],          # 本层 per-expert 负载
    layer_placement: dict[int, BankSlotTable],  # 本层 per-rank 放置
    layer_types: dict[str, dict[int, str]],     # 本层 {"w13": {e: type}, "w2": {e: type}}
    spare_budget: int,                          # 本层可用 spare 槽数
    byte_budget: int,                           # 本层字节预算
) -> list[ExpertMove]:
    """为一层独立规划冗余复制。"""

    # Phase 1: 按负载排序，选出本层热点候选
    candidates = sorted(layer_loads.items(), key=lambda x: -x[1])

    # Phase 2: 逐个尝试填入类型匹配的 spare 槽
    moves = []
    used_slots = set()  # (rank, slot) 已用

    for expert_id, load in candidates:
        if len(moves) >= spare_budget:
            break

        # 本层该专家的实际类型对
        e_type = (
            layer_types["w13"].get(expert_id, "vq2"),
            layer_types["w2"].get(expert_id, "vq2"),
        )

        # 跳过非对称类型（当前 spare 只支持对称类型）
        # 后续版本可支持非对称 spare
        if e_type[0] != e_type[1]:
            continue

        # 找目标: 类型匹配 + 本 rank 无此专家副本 + 字节预算内
        best_target = None
        for rank in sorted(layer_placement):
            table = layer_placement[rank]

            # C6 约束: 每 rank 至多一个副本
            if table.slot_of(expert_id) is not None:
                continue

            for slot in table.free_slots(e_type[0]):
                if (rank, slot) in used_slots:
                    continue
                if table.slot_types[slot] != e_type:
                    continue
                if table.bytes_used + expert_bytes(e_type) > byte_budget:
                    continue
                if best_target is None or table.bytes_used < best_target[2]:
                    best_target = (rank, slot, table.bytes_used)

        if best_target is None:
            continue  # 无匹配 spare, 跳过此专家

        dst_rank, dst_slot, _ = best_target
        src_rank, src_slot = locate_expert(layer_placement, expert_id)

        moves.append(ExpertMove(
            kind=MOVE_FILL,
            expert_id=expert_id,
            quant_type=e_type[0],
            src_rank=src_rank, src_slot=src_slot,
            dst_rank=dst_rank, dst_slot=dst_slot,
        ))
        used_slots.add((dst_rank, dst_slot))
        layer_placement[dst_rank].fill(e_type[0], dst_slot, expert_id)

    return moves
```

### 2.2 逐层负载获取

Ring 计数器已经是 `[num_layers, local_experts]`（逐层数据已有）。关键是 scatter 后按层拆分：

```python
def per_layer_loads(global_window: Tensor, layer_idx: int) -> dict[int, float]:
    """从全局窗口张量中提取某一层的 per-expert 负载。

    global_window: [1, num_layers, total_experts] (accumulated)
    返回: {global_expert_id: load}
    """
    layer_row = global_window[0, layer_idx]  # [total_experts]
    return {e: layer_row[e].item() for e in range(layer_row.numel()) if layer_row[e] > 0}
```

### 2.3 逐层 Placement 构建

```python
def build_per_layer_placements(
    num_experts: int,          # 256 逻辑专家
    ep_size: int,
    per_layer_types: dict[int, dict[str, dict[int, str]]],  # layer → proj → expert → type
    spare_slots: dict[str, int],  # {"vq2": 4, "mxfp4": 2} per rank
) -> dict[int, dict[int, BankSlotTable]]:
    """为每层构建独立的 BankSlotTable（含该层的真实类型）。"""

    placements = {}
    for layer in range(num_layers):
        placements[layer] = {}
        for rank in range(ep_size):
            placements[layer][rank] = build_linear_baseline(
                num_experts, ep_size, rank,
                quant_types=per_layer_types[layer],  # ← 逐层类型！
                spare_slots=spare_slots,
            )
    return placements
```

### 2.4 逐层 log2phy

```python
def rebuild_per_layer_remap(
    layer_idx: int,
    layer_placement: dict[int, BankSlotTable],
    ep_size: int,
    ep_rank: int,
    capacity: int,  # bank 槽数 (live + spare)
) -> Tensor:
    """为单层重建 log2phy 映射（容量分块物理空间）。

    单副本: bijection
    多副本: rank-aware rotation (DeepInfer 公式)
    """
    live_n = layer_placement[0].num_experts // ep_size  # 逻辑 live 数
    remap = torch.zeros(num_experts, dtype=torch.int64)

    # 收集 (expert, physical_slots) 对
    slots_by_expert = defaultdict(list)
    for rank in range(ep_size):
        for slot, expert in enumerate(layer_placement[rank].residents()):
            if expert is not None:
                slots_by_expert[expert].append(rank * capacity + slot)

    for expert, physicals in slots_by_expert.items():
        if len(physicals) == 1:
            remap[expert] = physicals[0]
        else:
            physicals.sort()
            remap[expert] = physicals[(ep_rank + expert) % len(physicals)]

    return remap
```

---

## 3. 数据流变更

### 当前流

```
Ring 计数器 [L, 70] → D2H → scatter(64 indices) → 全局窗口 [1, L, 256]
                                                       ↓
                                          Controller.record_step()
                                          (聚合所有层到一个负载视图)
                                                       ↓
                                          ReplicaAllocator (全局)
                                          TCSBPlanner (全局)
                                                       ↓
                                          共享 placement 变更
                                                       ↓
                                          Migrator 逐层执行 (但方案相同)
```

### 目标流

```
Ring 计数器 [L, 70] → D2H → scatter(64 indices) → 全局窗口 [1, L, 256]
                                                       ↓
                                          Controller.record_step()
                                          (保留逐层视图, 不聚合)
                                                       ↓
                                          for layer in 0..42:
                                              per_layer_replicas(layer_loads[layer])
                                              per_layer_swaps(layer_loads[layer])
                                                       ↓
                                          per-layer placements 变更
                                                       ↓
                                          Migrator 逐层执行 (方案逐层独立)
                                                       ↓
                                          per-layer log2phy 重建
```

---

## 4. 代码改动清单

| 文件 | 改动 | 说明 |
|---|---|---|
| `controller.py` | `self.placement` → `self.placements` | 逐层字典 |
| `controller.py` | `_run_planning()` 逐层循环 | 每层独立调 allocator + planner |
| `controller.py` | `_finish_cycle()` 逐层 finish | 每层独立回到 HEAT |
| `planner.py` | `ReplicaAllocator.allocate()` 加 `layer_types` 参数 | 逐层类型匹配 |
| `placement.py` | `build_linear_baseline()` 接受逐层 `quant_types` | 不再用 layer 0 代表 |
| `full_ffn_runtime.py` | `MPRuntime` 构建逐层 placements | 初始化逐层 |
| `eplb_mp_driver.py` | `_rebuild_routing_remap()` 改为逐层 | 每层独立 remap |
| `eplb_mp_driver.py` | `module.log2phy` 每层独立张量 | 不再共享一个 tensor |
| `migrator.py` | 无改动 | 已经逐层执行 |
| `eplb_mp_driver.py` | scatter 保持 64 live 槽 | spare 流量后续接入 |

---

## 5. D2D 传输量分析

| 方案 | 每周期 fill 次数 | 传输量/次 | 总量 |
|---|---|---|---|
| 全局（当前） | 15 专家 × 43 层 = 645 | 12.5-25 MB | 8-16 GB |
| **逐层（目标）** | 2 专家/层 × 43 层 = 86 | 12.5-25 MB | **1-2 GB** |

逐层方案传输量减少 **8×**，且只复制真正需要的层。

---

## 6. 约束与限制

| 约束 | 当前状态 | 解决 |
|---|---|---|
| Spare 类型仍为对称 | `(vq,vq)` 或 `(mx,mx)` | 非对称层 `(vq,mx)` 跳过（不 fill） |
| Bank spare 类型建库时焊死 | 逐层不可变 | 逐层 planner 只选类型匹配的热点 |
| log2phy 需要逐层独立 | 当前共享一个 tensor | 改为逐层张量（内存开销可忽略） |
| 窗口 scatter 只覆盖 live 槽 | spare 槽流量不进 planner | 后续扩展 scatter 到全槽 |

---

## 7. 实现优先级

1. **P0**: `controller.py` 逐层 placement + 逐层 planning（核心架构变更）
2. **P0**: `eplb_mp_driver.py` 逐层 log2phy（路由正确性）
3. **P1**: `planner.py` 逐层类型匹配（消除 724 次拦截）
4. **P1**: `full_ffn_runtime.py` 逐层初始化
5. **P2**: 非对称 spare 槽支持（`(vq,mx)` 类型层的 fill）
6. **P2**: scatter 扩展到 spare 槽（副本流量计入负载视图）
