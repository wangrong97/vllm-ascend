#!/usr/bin/env bash
# night_plan_1124: 两阶段夜间计划(2026-11-25 00:00 起, 由 cron 拉起)
#   阶段1: E4 续跑出复用缓存(gpqa 220 条 + aime 150), E1/E2 秒过 → .finished
#   阶段2: 清全部标记与续跑缓存, E1→E2→E4 全量重跑一轮(两轮数据并存互不覆盖)
# 机制: 复用 night1119 的 supervisor(60s 重拉+30min 3 次熔断)/gate/smoke/watchdog;
#       编排已支持崩溃自动更新 .resume_* 标记(被 kill 后下轮自动接力)。
set -uo pipefail
OUT=/mnt/share/w00608002/work/eplb/output/night_exp_20261119
SUP=/mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/night1119/night_exp_supervisor.sh
PLOG=$OUT/plan.log

log(){ echo "[$(date '+%m-%d %H:%M:%S')] [plan] $*" >> "$PLOG"; }

clean_procs(){
  pkill -9 -f 'run_evalscope_accuracy' 2>/dev/null
  pkill -9 -f 'vllm[.]entrypoints' 2>/dev/null
  pkill -9 -f 'run_pd_w2a8_eager_graph' 2>/dev/null
  pkill -9 -f 'load_balance_proxy' 2>/dev/null
  pkill -9 -f 'VLLM::' 2>/dev/null
  sleep 5
}

wait_hbm_idle(){  # 最多等 30min 回落
  for i in $(seq 1 60); do
    busy=$(npu-smi info 2>/dev/null | grep -oE '[0-9]+ */ *98304' | tr -d ' ' | awk -F/ '$1>10000{c++} END{print c+0}')
    (( busy == 0 )) && return 0
    sleep 30
  done
  return 1
}

# ================= 阶段 1: E4 续跑出分 =================
log "=== 阶段1 启动: E4 续跑(gpqa 缓存接力 + aime 全量) ==="
clean_procs; wait_hbm_idle

# E1/E2 已有有效成绩, 打 done 标记让编排秒过, 直奔 E4
touch "$OUT/.e1_done" "$OUT/.e2_done"
# .resume_E4_mixed 已指向 025206(770 条); 崩溃时编排自动更新到最新 run

setsid nohup bash "$SUP" > /dev/null 2>&1 &
log "阶段1 supervisor 已拉起(E1/E2 秒过 → E4 续跑)"

while [[ ! -f "$OUT/.finished" && ! -f "$OUT/.halt" ]]; do sleep 60; done
if [[ -f "$OUT/.halt" ]]; then
  log "阶段1 熔断(.halt), 计划终止 — 排障后 rm .halt 可手工续"
  exit 1
fi
log "=== 阶段1 完成: E4 出分(.finished 已落) ==="

# ================= 阶段 2: E1/E2/E4 全量重跑一轮 =================
sleep 60
log "=== 阶段2 启动: 清标记+清续跑缓存, E1→E2→E4 全量重跑 ==="
clean_procs; wait_hbm_idle

rm -f "$OUT/.finished" "$OUT/.e1_done" "$OUT/.e2_done" "$OUT/.e4_done" "$OUT/.reran1"
rm -f "$OUT"/evalscope/.resume_*

setsid nohup bash "$SUP" > /dev/null 2>&1 &
log "阶段2 supervisor 已拉起(全链 E1→E2→E4, 预计 ~6h, 被 kill 自动接力)"

while [[ ! -f "$OUT/.finished" && ! -f "$OUT/.halt" ]]; do sleep 120; done
if [[ -f "$OUT/.finished" ]]; then
  log "=== 阶段2 完成: 第二轮全链出分 ==="
else
  log "阶段2 熔断或未完成 — 查看 supervisor.log / .halt"
fi
