#!/usr/bin/env bash
# 夜间编排启动器: 等到 2026-11-29 00:00 转 exec supervisor(断点续跑安全)
set -u
OUT=/mnt/share/w00608002/work/eplb/output/night_mod_1128
SUP=/mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/night1128/night_mod_1128.sh
mkdir -p "$OUT"
[[ -f "$OUT/.armed" ]] && { echo "already armed, refuse"; exit 1; }
echo $$ > "$OUT/.supervisor_pid"
touch "$OUT/.armed"
target=$(date -d "2026-11-29 00:00" +%s); now=$(date +%s)
(( target <= now )) && target=$((now + 5))   # 已过 0 点则 5s 后立即跑
echo "[$(date '+%F %T')] armed, sleep $((target-now))s until 2026-11-29 00:00" >> "$OUT/supervisor.log"
sleep $((target-now))
exec bash "$SUP"
