#!/usr/bin/env python3
"""双卡 A/B profiling trace 对比分析(d2_ab_levels_1128 产物)。

数据源: $OUT/<group>/profiling/dp0*/ASCEND_PROFILER_OUTPUT/trace_view.json
  (Chrome trace 数组; 本脚本只取 cat="dequeue" 设备执行事件, 与
   docs/eplb/EPLB_Profiling分析.md §1 口径一致 — 设备实际执行而非下发)

输出:
  1. 每组: 阶段算子表(次数/总耗时/avg/每步μs, 按步长归一)
  2. 跨组: EPLB 阶段差值表(验证层次1/2: dyn_legacy 的 129~172 插入点应坍缩为
     dyn_opt 每层 1 个融合算子; ring 步尾 2ops/步 应降为 2ops/heat_window)
  3. 原始算子 top-30(--raw, 首组; 用于核对融合算子的真实 kernel 名)

用法:
  python3 analyze_d2_ab_traces.py --out <root> [--groups off,dyn_legacy,dyn_opt]
      [--layers 12] [--rank dp0] [--raw]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import defaultdict

# dequeue 事件字段序固定: name,pid,tid,ts,dur,cat (见 §1 事件格式)
EVENT_RE = re.compile(
    r'"name": "([^"]+)", "pid": \d+, "tid": (\d+), "ts": "([0-9.]+)", '
    r'"dur": ([0-9.]+), "cat": "dequeue"'
)
CHUNK = 8 << 20  # 8MB 流式扫描

# 阶段分类(先命中先赢; 顺序重要: 融合算子须在通用 Inplace* 之前)
def classify(name: str) -> str:
    n = name.replace("Dequeue@", "")
    if "record_expert" in n or "RecordExpert" in n:
        return "EPLB:fused_record"        # 层次2 融合记账核
    if "InplaceZero" in n:
        return "EPLB:ring_zero"           # counters.zero_()
    if "FillScalar" in n:
        return "EPLB:ring_fill"           # window.copy_()
    if "Gather" in n:
        return "EPLB:log2phy"             # log2phy[topk_ids]
    if "Remainder" in n:
        return "EPLB:counted_apply"       # group_list 差分
    if "InplaceAdd" in n or "aclnnAdd" in n:
        return "EPLB:acc_add"             # 图内累计 add_(ring 累计模式)
    if "device_to_host" in n:
        return "EPLB:d2h"                 # 窗口 D2H
    if "Sub" in n or "Cat" in n or "Cumsum" in n:
        return "EPLB:legacy_stack"        # per_step 模式 stack/差分链
    if "InplaceCopy" in n:
        return "main:graph_copy"
    if "MixedQuant" in n:
        return "main:moe_compute"
    if "Index" in n:
        return "main:route_index"
    if "record_event" in n:
        return "main:stream_sync"
    if "host_to_device" in n:
        return "main:h2d"
    return ""  # 其余不计入阶段表(避免噪声), --raw 可查全量


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="d2_ab_levels 输出根目录")
    ap.add_argument("--groups", default="off,dyn_legacy,dyn_opt")
    ap.add_argument("--layers", type=int, default=12, help="减层层数(步数归一用)")
    ap.add_argument("--rank", default="dp0", help="取哪个 DP rank 的 trace")
    ap.add_argument("--raw", action="store_true", help="打印首组原始算子 top-30")
    return ap.parse_args()


def find_trace(root: str, rank: str) -> str | None:
    for cand in sorted(glob.glob(os.path.join(root, "profiling", f"{rank}*_ascend_pt",
                                              "ASCEND_PROFILER_OUTPUT", "trace_view.json*"))):
        if os.path.getsize(cand) > 1 << 20:  # >1MB 才是完整 trace
            return cand
    return None


def scan(path: str):
    """流式扫 trace_view.json, 产出阶段统计 + 原始名统计 + 每阶段流(tid)归属 + 时间窗."""
    stages: dict[str, list] = defaultdict(lambda: [0, 0.0])
    raw: dict[str, list] = defaultdict(lambda: [0, 0.0])
    stage_tids: dict[str, dict] = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    streams: dict[int, list] = defaultdict(lambda: [0, 0.0])
    ts_min, ts_max = None, None
    tail = ""
    with open(path, "r", errors="replace") as f:
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            data = tail + buf
            for m in EVENT_RE.finditer(data):
                name, tid, ts, dur = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))
                ts_min = ts if ts_min is None else min(ts_min, ts)
                ts_max = ts if ts_max is None else max(ts_max, ts)
                key = name.replace("Dequeue@", "")
                raw[key][0] += 1
                raw[key][1] += dur
                streams[tid][0] += 1
                streams[tid][1] += dur
                st = classify(name)
                if st:
                    stages[st][0] += 1
                    stages[st][1] += dur
                    t = stage_tids[st][tid]
                    t[0] += 1
                    t[1] += dur
            tail = data[-512:]  # 事件跨度 <512B, 跨块安全
    return stages, raw, stage_tids, streams, ts_min, ts_max


def main() -> int:
    args = parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    results = {}
    raw_printed = False
    for g in groups:
        root = os.path.join(args.out, g)
        trace = find_trace(root, args.rank)
        if trace is None:
            print(f"[{g}] 无 {args.rank} trace(跳过) — 检查 {root}/profiling/")
            continue
        print(f"[{g}] 解析 {os.path.basename(trace)} ({os.path.getsize(trace)/1e6:.0f}MB)...",
              file=sys.stderr)
        stages, raw, stage_tids, streams, t0, t1 = scan(trace)
        window_s = (t1 - t0) / 1e6 if t0 is not None else 0.0
        # 步长: 优先用客户端 TPOT(metrics.txt); 没有则按窗口显示
        tpot_ms = None
        mfile = os.path.join(root, "metrics.txt")
        if os.path.isfile(mfile):
            for line in open(mfile):
                if line.startswith("TPOT_avg="):
                    m = re.search(r"[\d.]+", line.split("=", 1)[1])
                    tpot_ms = float(m.group(0)) if m else None
                    break
        steps = int(window_s * 1000 / tpot_ms) if tpot_ms else 0
        results[g] = dict(stages=stages, raw=raw, stage_tids=stage_tids, streams=streams,
                          steps=steps, window=window_s)
        print(f"\n==== {g} ====")
        print(f"窗口 {window_s:.1f}s"
              + (f", 步数≈{steps} (客户端TPOT {tpot_ms}ms), 每步设备μs 见末列" if steps else ""))
        print(f"{'阶段':<22}{'次数':>9}{'总ms':>10}{'avgμs':>9}{'μs/s':>9}"
              + (f"{'每步μs':>9}" if steps else ""))
        for st, (c, tot) in sorted(stages.items(), key=lambda kv: -kv[1][1]):
            line = (f"{st:<22}{c:>9}{tot/1e3:>10.1f}{tot/max(1,c):>9.1f}"
                    f"{tot/max(1e-9,window_s):>9.1f}")
            if steps:
                line += f"{tot/max(1,steps):>9.1f}"
            print(line)

        # 流归属: decode 流 = 承载 moe_compute 的 tid; EPLB 阶段落在哪条流
        decode_tids = {
            tid for tid, _c in stage_tids.get("main:moe_compute", {}).items()
        } | {tid for tid, _c in stage_tids.get("main:graph_copy", {}).items()}
        eplb_total = sum(v[1] for st, m in stage_tids.items() if st.startswith("EPLB") for v in m.values())
        eplb_on_decode = sum(v[1] for st, m in stage_tids.items() if st.startswith("EPLB")
                             for tid, v in m.items() if tid in decode_tids)
        print(f"\n流归属: decode 流={sorted(decode_tids)}; EPLB 阶段设备时间 "
              f"{eplb_on_decode/1e3:.1f}ms/{eplb_total/1e3:.1f}ms 在 decode 流上"
              f"({100*eplb_on_decode/max(1e-9,eplb_total):.1f}%, 其余在私有/迁移流=已掩盖)")
        top_streams = sorted(streams.items(), key=lambda kv: -kv[1][1])[:5]
        print("Top 流(按设备时间): " + ", ".join(f"tid{t}={d/1e3:.0f}ms/{c}次" for t, (c, d) in top_streams))

        if args.raw and not raw_printed:
            raw_printed = True
            print(f"\n[{g}] 原始算子 top-30 (按总耗时):")
            for k, (c, tot) in sorted(raw.items(), key=lambda kv: -kv[1][1])[:30]:
                print(f"  {k:<55}{c:>8}  {tot/1e3:>9.1f}ms")

    # 跨组 EPLB 差值
    eplb_stages = [st for st in ("EPLB:fused_record", "EPLB:ring_zero", "EPLB:ring_fill",
                                 "EPLB:log2phy", "EPLB:counted_apply", "EPLB:acc_add",
                                 "EPLB:d2h", "EPLB:legacy_stack")
                   if any(st in r["stages"] for r in results.values())]
    if len(results) > 1 and eplb_stages:
        print("\n==== EPLB 阶段跨组对比(每步μs | 次数/步) ====")
        hdr = f"{'阶段':<22}" + "".join(f"{g:>22}" for g in results)
        print(hdr)
        for st in eplb_stages:
            row = f"{st:<22}"
            for g, r in results.items():
                c, tot = r["stages"].get(st, [0, 0.0])
                row += f"{tot/max(1,r['steps']):>12.1f} {c/max(1,r['steps']):>8.1f}"
            print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
