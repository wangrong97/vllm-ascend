# EPLB 四泳道迁移流水详解

> 数据源: dynamic_b32 / DP3 rank / cycle=3 · GSM8K 全量 1319 条 · 32 并发 · 2026-11-27 20:05~20:08
> 交互式图: `output/eplb_dbatch_sweep_1127/migration_pipeline.html`
> 代码: `vllm_ascend/worker/v2/eplb_mp_driver.py` + `vllm_ascend/eplb/mp/`(链路说明见实现文档 §5)

---

## 目录

1. [全局视角:谁在哪条流上跑](#1-全局视角谁在哪条流上跑)
2. [泳道 0:decode 流(记账)](#2-泳道-0decode-流记账)
3. [泳道 1:后台线程(规划)](#3-泳道-1后台线程规划)
4. [泳道 2:后台线程(迁移执行)](#4-泳道-2后台线程迁移执行)
5. [泳道 3:decode 流(drain + install)](#5-泳道-3decode-流drain--install)
6. [四泳道同步关系图](#6-四泳道同步关系图)
7. [D2H 本地窗口详解](#7-d2h-本地窗口详解)
8. [放置镜像 mirror 详解](#8-放置镜像-mirror-详解)
9. [迁移语义:交换 vs 复制](#9-迁移语义交换-vs-复制)
10. [汇总表](#10-汇总表)

---

## 1. 全局视角:谁在哪条流上跑

```
┌─────────────────────────────────────────────────────────────────┐
│  NPU 设备                                                       │
│  ┌───────────────┐  ┌──────────────────┐  ┌────────────────┐  │
│  │ decode 流     │  │ migration 流     │  │ 私有流(worker) │  │
│  │ (默认流)      │  │ (HCCL P2P 专用) │  │ (D2H + gloo)   │  │
│  └───────┬───────┘  └────────┬─────────┘  └───────┬────────┘  │
│          │                   │                    │            │
│  图回放+记账+install    P2P 字节传输         窗口 D2H+聚合     │
└──────────┼───────────────────┼────────────────────┼────────────┘
           │                   │                    │
┌──────────┼───────────────────┼────────────────────┼────────────┐
│  Python 线程                                                      │
│  ┌───────┴────────┐  ┌────────┴────────┐  ┌───────┴─────────┐  │
│  │ 主线程          │  │ 后台线程         │  │ 后台 worker     │  │
│  │ (EngineCore)   │  │ (mp-eplb-async) │  │ (同一个线程)    │  │
│  └────────────────┘  └─────────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

**泳道 0 和泳道 3 在同一条 decode 流上**(主线程提交),**泳道 1 和泳道 2 在同一个后台线程上**——但它们在时间上交错,画成四条泳道是为了展示**逻辑阶段**的并行关系。

---

## 2. 泳道 0:decode 流(记账)

### 做什么

每个 decode step 的 `execute_model` 尾部:

```python
window[i].copy_(counters)   # 1 个异步 copy 算子: 把 [43层, 64专家] 的计数快照存入环形槽 i
counters.zero_()             # 1 个异步 fill 算子: 清零计数器, 供下一拍累加
```

### 时间线

```
step 0:   [图回放(含 counted_apply 累加)] → [copy→槽0] → [zero]
step 1:   [图回放] → [copy→槽1] → [zero]
...
step 42:  [图回放] → [copy→槽42] → [zero] → ★窗口边界! 提交给 worker
step 43:  [图回放] → [copy→槽0(缓冲B)] → [zero]    ← 切到另一个缓冲, 与 worker 并行
```

### 关键设计

| 设计点 | 原因 |
| --- | --- |
| 计数器是**单个** `[43, 64]` 共享张量 | 图内的 `add_` 地址恒定(行视图),不需要 stack |
| **双窗口缓冲**(A/B 交替) | worker 读 A 时 decode 写 B,无竞争 |
| 每步只有 2 个算子(不是 86 个) | ring 优化(§5.3.1):消掉 v4 时代的 43×stack + 43×zero |
| 含 dummy 步也执行 | v2 时代教训:DP rank 对 dummy 判定不一致 → 集合错位死锁 → 改无条件 |

### 窗口边界(step 43)发生什么

```
主线程:  event.record() → submit_window(窗口A, event, buf_id=0) → 立即返回
         (decode 流继续跑 step 43, 写窗口B)

worker:  收到窗口A → 私有流 wait_event(等 decode 写完)
         → D2H 本地窗口 [43步, 43层, 64专家] → pinned buffer (~956KB)
         → CPU 散射: 按存活 mirror 把本地槽计数映射到逻辑专家列
         → gloo all_reduce(cpu_group): 4 rank 求和 → 全局窗口 [43, 43, 256]
         → 标记 buf_id=0 free → 逐行重放 43 步 feed_global_window
```

**为什么用 gloo 不用 HCCL**:DP 各 rank 步频天然不同,私有流上的 device all_reduce 与 decode 图内 all2all 在共享 HCCL 通信子上发出顺序错配 → 集合配对互等 → 服务楔死(§12.3 根因)。gloo 走 TCP/CPU,与 NPU 链路物理不相交。

---

## 3. 泳道 1:后台线程(规划)

### 触发条件

```
controller.phase == HEAT 且 step >= 43  →  _run_planning()
```

### 做什么(单次执行,~10ms 级)

```
输入: 全局窗口(来自泳道 0 的 gloo 聚合)
  ↓
1. 逐专家聚合: loads[e] = Σ_{steps,layers} window[s][l][e]
   launches[e] = 有流量的步数
  ↓
2. 计算成本: unit_cost[e] = load × cost_table[type(e)]
   (vq2 1.0×, mxfp4 1.9× 字节比)
  ↓
3. rank 成本: cost[r] = Σ_{e on r} loads[e] × unit_cost[e]
  ↓
4. 类型感知 TCSB 选型:
   for K 轮:
     hot = max cost rank, cold = min cost rank
     for e_out in hot 的槽:
       for e_in in cold 的槽:
         ✗ 槽位 (w13,w2) 类型对不匹配 → 跳过(不过兼容门,不浪费预算)
         ✓ gain = max(before) - max(after) > 0 → 候选
     选 gain 最大的 (e_out ↔ e_in) 交换
  ↓
5. 生成 units: 每个 move × 43 层 → (layer, move) 交错序列
   非末层 unit 包 _MoveCarrier(apply_mirror=False)
   末层 unit 用原 move(apply_mirror=True)
```

### 日志对应

```
cycle=3 planned: experts_active=256/256 total_rows=149494
  rank_loads=['25683', '31456', '48977', '43378']
  top5_experts=[(130, '1557'), (181, '1530'), (142, '1523'), (233, '1429'), (104, '1326')]
  moves=8
```

### 关键设计:为什么 mirror 只在末层变更

放置镜像是**全 rank 共享**的状态(所有层看到同一个表)。如果每个 unit 都改 mirror,第 1 层迁移完后 mirror 就指向新位置,第 2~43 层的 P2P 源槽查找会落空(bug N)。所以:

- 非末层 unit:只传输字节 + 队列 install,**不动 mirror**(_MoveCarrier)
- 末层 unit:传输 + install + **变更 mirror** → 下一周期全局视图一致

---

## 4. 泳道 2:后台线程(迁移执行)

### 每个 unit 的执行(约 31ms/步 = 1 个 decode step)

```
on_step_begin:
  ├─ prepare_layer(layer, moves, staging_capacity)
  │   ├─ 兼容门(位图): 目标槽 (w13,w2) 类型对 == 到达专家自身类型?
  │   │   └─ 不匹配 → 整 move 丢弃(日志 "skipping byte-incompatible")
  │   ├─ staging entry 分配: 每 (move, 投影) 1 个全量 entry(weight+table+row_scale)
  │   └─ 生成 rank 对称 P2POp 列表(携 src_slot, 双方配对)
  │
  └─ issue(ops, layer) → HCCLCommBackend.issue @ migration stream:
      ├─ send: 本 rank 持有的专家字节区间(bank 位图 layout 切片)
      ├─ recv: 分代 staging 池目标缓冲(懒绑定, 增长重绑=新代)
      └─ dist.batch_isend_irecv(p2p)   ← 提交到 migration 流, 与 decode 流并行!

on_step_end:
  └─ commit_layer(layer):
      ├─ comm.wait(handle)          ← 等 P2P 字节到齐(失败→状态机回退 WAITING)
      ├─ ★延迟设备提交队列: (layer, install_plan+代, index_syncs) 入队
      │   (不直接写设备! install 必须在 decode 流的步间隙做)
      ├─ 镜像变更: 仅末层 unit 的 _apply 生效(MoveCarrier 门控)
      └─ applied += 1
```

### 日志对应

```
cycle=3 migrate: layer=0  applied=1 skipped=0 (pending device commits: 1 layer(s))
cycle=3 migrate: layer=4  applied=1 skipped=0 (pending device commits: 2 layer(s))
cycle=3 migrate: layer=6  applied=1 skipped=0 (pending device commits: 3 layer(s))
```

### 关键设计:migration 流 ≠ decode 流

| 操作 | 放哪条流 | 原因 |
| --- | --- | --- |
| P2P 字节传输(isend/irecv) | **migration 流** | 只读源 bank + 写私有 staging → 与 decode 流图回放**读读安全**,全程重叠 |
| install(staging→bank 槽) | **decode 流** | 写 bank + 下拍回放读 bank 是**写读竞争** → 必须在步间隙按流序串行 |
| mirror 变更 | 后台线程(python) | 纯 host 操作,无设备竞争 |

---

## 5. 泳道 3:decode 流(drain + install)

### 每个 decode step 的 flush() 开头

```
flush():
  ├─ _drain_device_commits()
  │   ├─ pending > 0?
  │   │   └─ decode 流 wait_event(transfer_done)   ← 等 migration 流的字节到齐
  │   ├─ drain_device_commits(max_layers=1)          ← 每步只 drain 1 层
  │   │   ├─ install: staging → bank 槽前缀 copy_   ← 写 bank(此时无回放在读)
  │   │   ├─ P2 索引刷新(默认关, bring-up)
  │   │   └─ record install_done 事件               ← migration 流等它再发下周期
  │   └─ 周期完全落位?(pending==0 且 phase != migrate)
  │       └─ ★rebuild log2phy: 按存活 mirror 重建 logical→physical 映射
  │
  └─ ring flush: window[i].copy_(counters) + counters.zero_  ← 泳道 0 的工作
```

### 时间线(放大 3 步)

```
decode 流:
  step N:   [图回放(读 bank 旧状态)] → [drain layer_5 → install(写 bank 槽 X)] → [ring copy+zero]
  step N+1: [图回放(读 bank: 槽X已更新!)] → [drain layer_6 → install] → [ring]
  step N+2: [图回放] → [drain layer_7 → install] → [ring]
                        ↑
              每步只 drain 1 层 → 83 层需 83 步 ≈ 2.6s
              (与图回放串行, 但 install 是小拷贝, 每步仅增加 ~0.1ms)
```

### 为什么每步只 drain 1 层

- install 写 bank 槽 → 必须在两拍回放的**间隙**执行(不能与回放并行)
- 1 层的 install = w13 + w2 两个投影的槽前缀 copy_(几 MB) ≈ **~0.1ms**
- 83 层摊到 83 步 = 每步额外 ~0.1ms → 对 TPOT 影响 <0.5%
- 如果一次 drain 全部 83 层 → 一个步间隙要拷 ~200MB → **~100ms 停顿**(用户可感知的 jank)

---

## 6. 四泳道同步关系图

```
时间 ───────────────────────────────────────────────────────────▶

泳道0  ██████░██████░██████░...░█████░  [copy+zero × 43 步] ──→ ★boundary ──→ ██████░...
                                          (gloo 聚合 ~ms)          ↓
泳道1                                     ┌──── plan ────┐
                                          │ 8 moves 选型  │ (单次, ~10ms)
                                          └──────┬───────┘
                                                 ↓
泳道2                                    ┌─u0─┬─u1─┬─u2─...─u82─┐
                                         │P2P │P2P │P2P │  ...  │
                                         │(mig│(mig│(mig│       │
                                         │str)│str)│str)│       │
                                         └─┬──┴─┬──┴─┬───...──┬─┘
                                           │    │    │          │
泳道3                                    ┌─i0─┬─i1─┬─i2─...─i82─┐ ★log2phy
(decode流                                 │ins │ins │ins │  ...  │ flip
 步间隙)                                  └────┴────┴────┴───────┘
                                                                    ↓
                                                            ██████ (下一周期)

同步点:
  ★boundary: 泳道0 → 泳道1 (窗口提交, event + 队列)
  每个 u→i:   泳道2 → 泳道3 (transfer_done 事件 → drain)
  i→下一u:    泳道3 → 泳道2 (install_done 事件 → migration 流安全发下一轮)
  ★log2phy:  泳道3 (全部 install 落位后才翻转路由)
```

---

## 7. D2H 本地窗口详解

### 数据内容

```
计数器 counters [43 层, 64 本地专家]  int64  (device 常驻张量)
                ↑ 图内 counted_apply 每步累加本 rank 各专家的路由行数

环形窗口 window[43 步, 43 层, 64 本地专家]  int64  (device, 双缓冲)
                ↑ 每步 ring flush 把计数器整块快照存入第 i 槽, 然后清零计数器
```

### D2H 传输的内容

```
D2H 传的就是这个 window: [43 步, 43 层, 64 本地专家] ≈ 956KB int64

含义: window[s][l][e] = 第 s 步、第 l 层、本 rank 第 e 个槽上
                          被路由到的 token 行数
```

### 为什么要传

慢环(规划器)需要这份整数表来决策"哪些专家热、哪些冷、搬哪个"——但规划器跑在 **Python/CPU** 上,而计数器在 **NPU 显存**里。所以窗口攒满 43 步后,后台 worker 把整块数据从显存拷到主机 pinned buffer(gloo 聚合的前置步骤)。

### 传输后的处理链

```
[D2H] 本地窗口 → pinned buffer (956KB)
        ↓
[CPU] 散射: 本地槽计数 → 逻辑专家列(按存活 mirror 映射)
        ↓
[gloo] all_reduce(cpu_group): 4 rank 求和
        ↓
结果: global_window [43 步, 43 层, 256 全局专家] (~3.7MB)
        ↓
[Python] 逐行重放 43 步 → controller.record_step → 规划器消费
```

### 与整个流程的关系

```
泳道 0(记账): 每步 2 个 device op(ring 写+清零)
                  ↓ 43 步后
[★ D2H 就是这里] ← 私有流上的一次性传输
                  ↓
泳道 1(规划): 消费全局窗口 → 选出 moves
```

**一句话**:D2H 本地窗口 = 把"过去 43 步每层每个专家被路由了多少 token"这张整数表从 NPU 显存搬到主机内存,供 Python 规划器使用——这是慢环唯一的 device→host 数据流(每周期 ~1MB,毫秒级)。

---

## 8. 放置镜像 mirror 详解

### 它是什么

```python
controller.placement = {
    0: BankSlotTable,   # rank 0 的放置表
    1: BankSlotTable,   # rank 1 的放置表
    2: BankSlotTable,   # rank 2 的放置表
    3: BankSlotTable,   # rank 3 的放置表
}
```

每个 `BankSlotTable` 内部:

```python
slots[("w13", "vq2")]   = [0, 1, 2, ..., 63, -1, -1]  # 该 rank 各槽放的专家 ID(-1=空)
slots[("w13", "mxfp4")] = [...]
slots[("w2",  "vq2")]   = [...]
slots[("w2",  "mxfp4")] = [...]
slot_types               = [("vq2","vq2"), ("vq2","mxfp4"), ...]  # 每槽固定的字节类型对
type_of                  = {"w13": {0:"vq2", 1:"mxfp4", ...}, "w2": {...}}  # 专家自身类型
```

### 它"镜像"的是什么

```
NPU 设备侧(真实状态):                    主机侧(mirror):
┌──────────────────────────┐            ┌──────────────────────────┐
│ rank 0                   │            │ placement[0]             │
│   bank slot 3: expert 42 │ ←─ 镜像 ─→ │   slots[("w13","vq2")][3]=42 │
│   bank slot 7: expert 130│            │   slots[("w13","vq2")][7]=130│
│   (字节内容在显存)       │            │   (仅记录编号, 无字节)  │
└──────────────────────────┘            └──────────────────────────┘
```

**mirror 不存权重字节**,只存编号和类型——它是"哪个人住在哪个房间"的登记簿,不是房间里的人。

### 谁在用 mirror

| 消费者 | 用法 |
| --- | --- |
| **泳道 0 的窗口散射** | `live_scatter_index()`: 读 mirror 知道本 rank 槽 i 现在住的是逻辑专家几 → 把计数散射到正确的全局列 |
| **泳道 1 的规划器** | `rank_cost()` 计算: 遍历 mirror 各 rank 的 active 专家 → 算成本 → 选 swap 对 |
| **泳道 2 的 P2P 源查找** | `send_slices()` 用 `slot_of(expert)` 在 mirror 里找到源槽 → 切 bank 字节区间发送 |
| **泳道 3 的 log2phy 重建** | `_rebuild_routing_remap()` 遍历 mirror 全部槽位 → 生成 logical→physical 映射 |

### 为什么需要 mirror

| 没有 mirror 的话 | 有了 mirror |
| --- | --- |
| 要查"expert 130 在哪" → 必须读 NPU 设备上的索引张量 → 每次查询都是一次 D2H 同步(微秒~毫秒级) | 纯 Python dict 查找(纳秒级),零设备交互 |
| 规划器(Python)每步都要跟设备通信 | 规划器只跟 mirror 交互,**完全不碰设备** |
| P2P 源槽定位需要设备查询 | mirror 里 `slot_of(expert)` 秒查 |

### 一致性:mirror 何时更新

```
迁移周期内:
  unit 1~82(非末层): mirror 不动 ←─ _MoveCarrier(apply_mirror=False)
  unit 83(末层):     mirror 更新 ←─ _apply(move) 生效(swap/fill/evict)

也就是说:
  - P2P 传输 82 层期间, mirror 还是旧状态(源槽查找仍指向旧位置 ✓)
  - 第 83 层 commit 后, mirror 才切换到新状态
  - 下一周期的散射/规划/查找都基于新 mirror
```

这个"**只在末层变更**"的设计正是 bug N 的修复——如果每层都改 mirror,第 1 层搬完后 mirror 指向新位置,第 2~43 层的 P2P 源槽查找就落空了。

### mirror 与 log2phy 的关系

```
mirror:      "expert 130 在 rank 0 的 slot 7"       (放置事实)
                       ↓ 重建
log2phy[130] = 0 × 64 + 7 = 7                        (路由映射: 逻辑→物理)
                       ↓ 消费
topk_ids = log2phy[topk_ids]                         (token 重定址)
```

mirror 是**登记簿**,log2phy 是从登记簿**导出的查找表**——设备侧的图回放读 log2phy(值更新,图不重捕),Python 侧的规划/P2P 读 mirror。两者在"周期完全落位后"同步。

---

## 9. 迁移语义:交换 vs 复制

### 当前行为(swap-only)

```
rank 2 (热, 48977 rows)          rank 0 (冷, 25683 rows)
  slot 3: expert 130 ←─1557──┐    slot 7: expert 42 ←─300───┐
                              │                                │
         ┌──── P2P 双向 ─────┴────────────────────────────────┘
         │
         ▼
  swap 后:
  rank 2 slot 3: expert 42 (冷的来)    rank 0 slot 7: expert 130 (热的走)
```

- **e_out(热专家 130)离开 rank 2 的槽**, 字节搬到 rank 0
- **e_in(冷专家 42)离开 rank 0 的槽**, 字节搬到 rank 2
- **每个 rank 的专家数量不变** —— 只是内容换了

### 为什么不能复制

| 限制 | 根源 |
| --- | --- |
| EPLB 参数 | `R_vq2=0, R_mx4=0` —— 副本数为零 |
| bank 物理结构 | **spare 尾槽已整体移除**(实现文档 §11 #3) —— 内核对 count=0 组输出 NaN, spare 进 parameter shape 曾致启动挂死(8b5f75981) |
| fill 路径 | `_pick_fill_target` 虽然有代码, 但 `free_slots` 返回空集(无 spare) → fill 永远无目标 |

### 与基线/DeepInfer 的对比

| | 基线 vLLM EPLB | DeepInfer | mp-eplb(当前) |
| --- | --- | --- | --- |
| 冗余专家 | ✅ 4 个/rank(prefill) | ✅ 1 个/rank(decode) | ❌ **0 个**(swap-only) |
| 热点处理 | **复制**到 spare 槽 → 多副本分流 | **复制** → 副本轮转表分流 | **交换**到冷槽 |
| 分流机制 | `expert_replica_routing_table`(rank 感知轮转) | 副本轮转 gather | 无(单副本) |
| 收益上限 | 热点吞吐 × 副本数 | 同左 | 仅均衡 rank 间分布 |

### 交换的局限

```
交换前:  rank2 cost = 48977,  rank0 cost = 25683   (max/mean = 1.91×)
交换后:  rank2 cost = ~42000,  rank0 cost = ~33000  (max/mean ≈ 1.37×)
                                    ↑ 改善有限, 无法低于 max(mean) 约束
```

> **勘误（2026-11-28）**:上例数字取自 dbatch sweep b32 的 cycle=3——**per_step 小窗口的瞬时视角**,非稳态真值。同 capture 的 cycle=0 全量累计窗口(858 万 rows)显示 rank 均衡度 **1.001×(0.1%)**;cycle=1/2 也仅 ~1.06×。且 48977 实为 rows 而非字节加权 cost,1.91× 是 max/min(max/mean=1.31×)。ring 累计窗口(优化后唯一形态)在同模型 gsm8k 负载下实测稳态不均 **3.45%**(2026-11-28 八卡采集)。本节的定性结论不受影响反而被强化:rank 真均衡时 swap 无事可做,专家级热点(+29%)只能靠复制分摊。

**根本差异**:复制可以把一个 1557 行的热专家分给两个 rank 各 ~778 行;交换只能把它整个搬走,同时还要接收一个冷专家回来。在热点集中度不高(1.91×)时交换够用,但**无法突破单专家的物理上限**。

### 要实现复制需要什么

1. **#3 spare 容量**: bank 需要额外槽位 —— 要么内核支持 count=0 组不输出 NaN, 要么恢复"合法占位 ID + spare_indices"方案(79450ab65)且不进 parameter shape;
2. **ReplicaAllocator 启用**: R_vq2/R_mx4 > 0 时 Stage A 会做 EPLB 论文的摊余贪心分配;
3. **SplitTable 快环**(#6): 多副本的 token 分流需要查表插入路由后。

这三项正是实现文档 §11 台账上标"正式可用前需补"的核心项。

---

## 10. 汇总表

| | 泳道 0(记账) | 泳道 1(规划) | 泳道 2(迁移) | 泳道 3(安装) |
| --- | --- | --- | --- | --- |
| **谁执行** | 主线程 | 后台线程 | 后台线程 | 主线程 |
| **在哪条 NPU 流** | decode 流 | (纯 CPU) | migration 流 | decode 流 |
| **做什么** | ring 计数快照+清零 | TCSB 类型感知选型 | P2P 字节传输+staging | install(写 bank)+log2phy |
| **频率** | 每步(2 算子) | 每 43 步 1 次 | 每步 1 unit(迁移期) | 每步 1 层(迁移期) |
| **与 decode 的关系** | 步尾追加,异步 | 完全独立 | **并行**(读读安全) | 步间隙串行(写读安全) |
| **每步开销** | ~0.1ms | — | 0(decode 流上) | ~0.1ms |
| **同步依赖** | → 泳道1(窗口) | → 泳道2(units) | → 泳道3(done 事件) | → 下一轮(install_done) |
