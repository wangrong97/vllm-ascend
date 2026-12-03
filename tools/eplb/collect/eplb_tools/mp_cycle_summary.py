#!/usr/bin/env python3
"""Summarize [mp-eplb] cycle logs extracted from D-side serve stdout.

Input lines (controller.py:204/264/273, one per rank per cycle — DP4 下同
一 cycle 号会出现 4 次,来自 4 个 rank 的独立 driver):

  [mp-eplb] cycle=12 planned: experts_active=252/256 total_rows=12034.0 \
rank_loads=['3011', '2995', '3010', '3018'] top5_experts=[(3, '1205'), \
(7, '1102'), ...] moves=14 expected_cost=1.02
  [mp-eplb] cycle=12 plan-only: would migrate 14 move(s) across 43 layer(s), \
expected_cost=1.02
  [mp-eplb] cycle=13 planned: empty window (no load observed)

Output: a compact text summary — hotspot ratio (top1 / active 平均,即 §9
"1.15×" 的口径)、moves 分布、rank_loads 不均衡度 — 让逐 cycle 负载观测
在原始 serve 日志被清理后仍可复原。
"""
from __future__ import annotations

import argparse
import re
import statistics

PLANNED_RE = re.compile(
    r"cycle=(\d+) planned: experts_active=(\d+)/(\d+) total_rows=([\d.]+) "
    r"rank_loads=\[([^\]]*)\] top5_experts=\[([^\]]*)\] moves=(\d+)"
)
PLANONLY_RE = re.compile(
    r"cycle=(\d+) plan-only: would migrate (\d+) move\(s\) across (\d+) layer"
)
EMPTY_RE = re.compile(r"planned: empty window")
TUPLE_RE = re.compile(r"\((\d+),\s*'([\d.]+)'\)")


def _med(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def _pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))
    return ordered[index]


def _fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.2f}"


def summarize(lines: list[str]) -> dict:
    result: dict = {"planned": 0, "planonly": 0, "empty": 0}
    hotspot: list[float] = []
    moves: list[int] = []
    active: list[int] = []
    rows: list[float] = []
    imbalance: list[float] = []
    for line in lines:
        if EMPTY_RE.search(line):
            result["empty"] += 1
            continue
        match = PLANNED_RE.search(line)
        if match:
            result["planned"] += 1
            num_active = int(match[2])
            total_rows = float(match[4])
            active.append(num_active)
            rows.append(total_rows)
            moves.append(int(match[7]))
            top5 = TUPLE_RE.findall(match[6])
            if top5 and num_active:
                hotspot.append(float(top5[0][1]) / (total_rows / num_active))
            rank_values = [float(v) for v in re.findall(r"'([\d.]+)'", match[5])]
            if len(rank_values) >= 2 and max(rank_values) > 0:
                # Baseline-consistent (2026-12-01): balancedness = avg/max as in
                # vLLM EPLB log_balancedness; 1.0 = perfectly balanced.
                imbalance.append(sum(rank_values) / len(rank_values) / max(rank_values))
            continue
        if PLANONLY_RE.search(line):
            result["planonly"] += 1
    result.update(hotspot=hotspot, moves=moves, active=active, rows=rows, imbalance=imbalance)
    return result


def render(result: dict, source: str) -> str:
    out = [f"# mp-eplb 负载观测汇总(来源: {source})"]
    out.append(f"rank-cycle 行数: planned={result['planned']} "
               f"plan-only={result['planonly']} empty={result['empty']}"
               "  (DP4 下每 cycle 4 行,除以 4 即 cycle 数)")
    out.append("")
    out.append("指标                          min    p50    p90    max")
    for name, values in (
        ("热点比 top1/(total/active)", result["hotspot"]),
        ("rank_loads balancedness(avg/max)", result["imbalance"]),
    ):
        out.append(f"{name:<28s} {_fmt(min(values)) if values else 'nan':>6s}"
                   f" {_fmt(_med(values)):>6s} {_fmt(_pct(values, 90)):>6s}"
                   f" {_fmt(max(values)) if values else 'nan':>6s}")
    for name, values in (
        ("moves/cycle", [float(v) for v in result["moves"]]),
        ("experts_active", [float(v) for v in result["active"]]),
        ("total_rows/cycle", result["rows"]),
    ):
        out.append(f"{name:<28s} {_fmt(min(values)) if values else 'nan':>6s}"
                   f" {_fmt(_med(values)):>6s} {_fmt(_pct(values, 90)):>6s}"
                   f" {_fmt(max(values)) if values else 'nan':>6s}")
    out.append("")
    out.append("口径: hotspot=top1 行数/(total_rows/experts_active),§9 '1.15×' 即此口径;")
    out.append("      moves 为 planner 每 cycle 计划搬运数(plan_only 未执行)。")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="mp_eplb_cycles.log 路径")
    parser.add_argument("--output", required=True, help="汇总输出路径(txt)")
    args = parser.parse_args()
    try:
        with open(args.input, errors="replace") as handle:
            lines = handle.readlines()
    except OSError:
        lines = []
    result = summarize(lines)
    with open(args.output, "w") as handle:
        handle.write(render(result, args.input))


if __name__ == "__main__":
    main()
