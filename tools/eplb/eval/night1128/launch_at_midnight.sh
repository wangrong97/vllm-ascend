#!/usr/bin/env bash
# 夜间编排启动器(守护形态): 等到 2026-11-29 00:00, 然后循环拉起 supervisor
#   - supervisor 每轮以 .done/.replica_success/.dataset_decided 断点续跑(幂等)
#   - 退出码 0 = 全组完成; 非 0 = 仍有失败组 → 最多再拉起 2 轮(共 3 轮)
#   - supervisor 进程意外死亡(bash 被杀/OOM) → 守护循环重新拉起
set -u
OUT=/mnt/share/w00608002/work/eplb/output/night_mod_1201
SUP=/mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/night1128/night_mod_1128.sh
mkdir -p "$OUT"
[[ -f "$OUT/.armed" ]] && { echo "already armed, refuse"; exit 1; }
echo $$ > "$OUT/.guardian_pid"
touch "$OUT/.armed"
TARGET_DATE="${1:-2026-12-01 00:00}"
target=$(date -d "$TARGET_DATE" +%s); now=$(date +%s)
(( target <= now )) && target=$((now + 5))
echo "[$(date '+%F %T')] armed, sleep $((target-now))s until $TARGET_DATE" >> "$OUT/supervisor.log"
sleep $((target-now))

for round in 1 2 3; do
  echo "[guardian][$(date '+%F %T')] round $round: starting supervisor" >> "$OUT/supervisor.log"
  bash "$SUP" &
  SUP_PID=$!
  # 20min 停滞看门狗: supervisor 活着但 supervisor.log 20 分钟无任何新行
  # (长压测有 5min 心跳续活) → 判定卡死, 杀树重启(断点续跑幂等)
  stale_s=0
  last_size=$(stat -c %s "$OUT/supervisor.log" 2>/dev/null || echo 0)
  while kill -0 "$SUP_PID" 2>/dev/null; do
    sleep 60
    cur_size=$(stat -c %s "$OUT/supervisor.log" 2>/dev/null || echo 0)
    if [[ "$cur_size" == "$last_size" ]]; then
      stale_s=$((stale_s + 60))
    else
      stale_s=0; last_size=$cur_size
    fi
    if (( stale_s >= 2700 )); then
      echo "[guardian][$(date '+%F %T')] supervisor 停滞 ${stale_s}s, 判定卡死, 杀树重启" >> "$OUT/supervisor.log"
      kill -9 "$SUP_PID" 2>/dev/null
      for pat in '[r]un_pd_w2a8' '[l]oad_balance_proxy' '[v]llm.entrypoints' '[f]ixedlen_gsm8k'; do
        for p in $(ps -eo pid,cmd | grep -E "$pat" | awk '{print $1}'); do kill -9 "$p" 2>/dev/null; done
      done
      for p in $(ls /proc | grep -E '^[0-9]+$'); do
        ls -l "/proc/$p/fd" 2>/dev/null | grep -q davinci && kill -9 "$p" 2>/dev/null
      done
      break
    fi
  done
  wait "$SUP_PID" 2>/dev/null
  rc=$?
  echo "[guardian][$(date '+%F %T')] supervisor exited rc=$rc" >> "$OUT/supervisor.log"
  (( rc == 0 )) && break
  (( round < 3 )) && { echo "[guardian] retrying (resume-safe)" >> "$OUT/supervisor.log"; sleep 60; }
done
echo "[guardian][$(date '+%F %T')] done (last rc=$rc)" >> "$OUT/supervisor.log"
