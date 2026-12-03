#!/usr/bin/env bash
# restart_night1125.sh — 自修复循环的"修复后重验"入口
# 用法: bash restart_night1125.sh [--no-halt-clear]
#   1) 停旧 supervisor 全树(setsid 会话, pkill -g 整组) + 兜底清 vllm/ais_bench/NPU
#   2) 清 .halt/.halt_cards(--no-halt-clear 保留); .phase1_done/.group_done 续跑语义不变
#   3) 立即重启 supervisor(NIGHT_START_NOW=1, 不再等 0 点)
# 修复代码后跑本脚本即进入重验证; attempt 目录带 RUN_ID 不会覆盖旧失败留样。
set -u
OUT=/mnt/share/w00608002/work/eplb/output/night_mp_eplb_1125
SUP=/mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/night1125/night_mp_eplb_1125.sh
[[ -f "$SUP" ]] || { echo "缺 supervisor: $SUP"; exit 1; }
mkdir -p "$OUT"

pid=$(cat "$OUT/.supervisor_pid" 2>/dev/null || true)
if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
  pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
  echo "[restart] 停旧 supervisor pid=$pid pgid=$pgid"
  [[ -n "$pgid" ]] && pkill -g "$pgid" 2>/dev/null
  kill -9 "$pid" 2>/dev/null
  sleep 8
fi
# 兜底: 任何残留 vllm/serve/proxy/ais_bench + NPU python 进程
for p in $(ps -eo pid,cmd | awk '/[v]llm.entrypoints|[r]un_pd_w2a8|[p]roxy_server_exam|[a]is_bench/ {print $1}'); do kill -9 "$p" 2>/dev/null; done
sleep 3
for round in 1 2; do k=0
  for p in $(npu-smi info 2>/dev/null | awk '/Process id/{f=1;next} f&&/^\| [0-9]/{print $3}'); do
    [[ "$(readlink /proc/$p/exe 2>/dev/null)" == *python* ]] && { kill -9 "$p" 2>/dev/null; k=$((k+1)); }; done
  (( k == 0 )) && break; sleep 5
done

[[ "${1:-}" == "--no-halt-clear" ]] || rm -f "$OUT/.halt" "$OUT/.armed"
echo "[restart] 重启 supervisor(立即开始, 续跑标记保留: $(ls -a "$OUT" | grep -E '^\.(phase1_done|halt)' | tr '\n' ' '))"
NIGHT_START_NOW=1 setsid nohup bash "$SUP" >> "$OUT/supervisor.log" 2>&1 &
sleep 3
echo "[restart] 新 supervisor pid=$(cat "$OUT/.supervisor_pid" 2>/dev/null)"
tail -3 "$OUT/supervisor.log"
