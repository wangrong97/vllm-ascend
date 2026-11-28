#!/usr/bin/env bash
# 夜间编排启动器(守护形态): 等到 2026-11-29 00:00, 然后循环拉起 supervisor
#   - supervisor 每轮以 .done/.replica_success/.dataset_decided 断点续跑(幂等)
#   - 退出码 0 = 全组完成; 非 0 = 仍有失败组 → 最多再拉起 2 轮(共 3 轮)
#   - supervisor 进程意外死亡(bash 被杀/OOM) → 守护循环重新拉起
set -u
OUT=/mnt/share/w00608002/work/eplb/output/night_mod_1128
SUP=/mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/night1128/night_mod_1128.sh
mkdir -p "$OUT"
[[ -f "$OUT/.armed" ]] && { echo "already armed, refuse"; exit 1; }
echo $$ > "$OUT/.guardian_pid"
touch "$OUT/.armed"
target=$(date -d "2026-11-29 00:00" +%s); now=$(date +%s)
(( target <= now )) && target=$((now + 5))
echo "[$(date '+%F %T')] armed, sleep $((target-now))s until 2026-11-29 00:00" >> "$OUT/supervisor.log"
sleep $((target-now))

for round in 1 2 3; do
  echo "[guardian][$(date '+%F %T')] round $round: starting supervisor" >> "$OUT/supervisor.log"
  bash "$SUP"
  rc=$?
  echo "[guardian][$(date '+%F %T')] supervisor exited rc=$rc" >> "$OUT/supervisor.log"
  (( rc == 0 )) && break
  (( round < 3 )) && { echo "[guardian] retrying (resume-safe)" >> "$OUT/supervisor.log"; sleep 60; }
done
echo "[guardian][$(date '+%F %T')] done (last rc=$rc)" >> "$OUT/supervisor.log"
