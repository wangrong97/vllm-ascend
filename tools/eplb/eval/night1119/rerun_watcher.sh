#!/usr/bin/env bash
# rerun watcher: 第一轮 09:00 前完成 → 清标记重跑一轮(最多一次), 增加评测数据
# 机制: 等 .finished → 时钟<09:00 且未重跑过(.reran1) → 清 done 标记 + 重启 supervisor
# (evalscope 每次生成时间戳子目录, 两轮数据并存互不覆盖)
set -uo pipefail
OUT=/mnt/share/w00608002/work/eplb/output/night_exp_20261119
SUP=/mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/night1119/night_exp_supervisor.sh
LOG=$OUT/supervisor.log
DEADLINE=$(date -d '2026-11-20 09:00' +%s)

while :; do
    [[ -f "$OUT/.finished" ]] && break
    [[ -f "$OUT/.halt" ]] && { echo "[$(date '+%m-%d %H:%M:%S')] [rerun] 熔断态, watcher 退出" >> "$LOG"; exit 0; }
    sleep 60
done

if (( $(date +%s) >= DEADLINE )) || [[ -f "$OUT/.reran1" ]]; then
    echo "[$(date '+%m-%d %H:%M:%S')] [rerun] 不满足重跑条件(≥09:00 或已重跑), 退出" >> "$LOG"
    exit 0
fi

touch "$OUT/.reran1"
mv "$OUT/main.log" "$OUT/main_round1.log" 2>/dev/null
rm -f "$OUT/.finished" "$OUT/.e1_done" "$OUT/.e2_done" "$OUT/.e4_done"
echo "[$(date '+%m-%d %H:%M:%S')] [rerun] 第一轮 09:00 前完成 → 清标记启动第二轮(成绩: evalscope/* 两轮时间戳目录并存)" >> "$LOG"
setsid nohup bash "$SUP" > /dev/null 2>&1 &
echo "[$(date '+%m-%d %H:%M:%S')] [rerun] 第二轮 supervisor 已拉起" >> "$LOG"
