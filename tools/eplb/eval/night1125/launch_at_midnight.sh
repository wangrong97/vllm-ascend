#!/usr/bin/env bash
# 夜间编排启动器: 等到 00:00, 记录 pid(exec 保持不变), 转 exec supervisor
set -u
OUT=/mnt/share/w00608002/work/eplb/output/night_mp_eplb_1125
SUP=/mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/night1125/night_mp_eplb_1125.sh
mkdir -p "$OUT"
[[ -f "$OUT/.armed" ]] && { echo "already armed, refuse"; exit 1; }
echo $$ > "$OUT/.supervisor_pid"
touch "$OUT/.armed"
target=$(date -d "tomorrow 00:00" +%s); now=$(date +%s)
echo "[$(date '+%F %T')] armed, sleep $((target-now))s until 00:00" >> "$OUT/supervisor.log"
sleep $((target-now))
exec bash "$SUP"
