#!/usr/bin/env bash
# d2_ab_group.sh — 双卡单组采集: 起服 -> 冒烟 -> warmup -> profiling 压测 -> 归档 -> 清场
# 用法: d2_ab_group.sh <tag> <eplb_mode> [plan]
#   tag          组名(off|dyn_opt), 也是输出子目录名
#   eplb_mode    off|dynamic
#   plan         可选字面量 "plan" = plan_only(只规划不搬运, 不设 EPLB_MIGRATE)
# 说明: MP_EPLB_FLUSH/MP_EPLB_FUSED_ACCOUNTING 开关已删除(2026-11-28),
#   driver 只有优化后实现(ring 累计 + 融合记账算子); 旧 per_step 路径在 EP2
#   下确定性 wedge, 已连带移除。
# 依赖环境变量(通常由 run_d2_ab_profiling.sh 设置):
#   OUT           输出根目录   MODEL 减层模型   DEVICES 卡列表   PORT 端口
#   NUM_PROMPTS   profiling 压测条数(默认 64)   WARMUP_PROMPTS 预热条数(默认 8)
# 产物: $OUT/$tag/{serve.log warmup.log press_prof.log metrics.txt mp_eplb_cycles.log
#                 profiling/} + .done|.failed
set -uo pipefail

TAG=$1; MODE=$2; PLAN=${3:-real}
REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
OUT=${OUT:-/mnt/share/w00608002/work/eplb/output/d2_ab_levels_1128}
MODEL=${MODEL:?需 MODEL(减层模型目录)}
DEVICES=${DEVICES:-4,5}
PORT=${PORT:-9003}
NUM_PROMPTS=${NUM_PROMPTS:-64}
WARMUP_PROMPTS=${WARMUP_PROMPTS:-8}
BENCH=/mnt/share/w00608002/work/benchmark
DATASET=gsm8k_gen_0_shot_cot_str_perf   # 与 eplb_pd8_eplb_1125 profiling 采集同变体
GDIR="$OUT/$TAG"; mkdir -p "$GDIR/profiling"
log() { echo "[$TAG][$(date '+%F %T')] $*" | tee -a "$GDIR/group.log"; }

# ---- NPU HBM 工具(npu-smi 输出按卡序 0..7; HBM 列右对齐 → 4 位数后两个空格、
#      5 位数后一个空格, 正则须容忍多空格; 偶发截断只回前几张卡 → 重试) ----
hbm_all() {
  local out n i
  for i in 1 2 3 4 5; do
    out=$(npu-smi info 2>/dev/null | grep -oE "[0-9]+ +/ 98304" | awk '{print $1}')
    n=$(grep -c . <<< "$out")
    (( n >= 8 )) && { echo "$out"; return; }
    sleep 2
  done
  echo "$out"
}
hbm_of() { hbm_all | awk -v i=$(($1 + 1)) 'NR==i{print $1; exit}'; }
# DEVICES 展开为下标数组(4,5 -> DEVS[0]=4 DEVS[1]=5), HBM 基线按同序存取
mapfile -t DEVS <<< "$(tr ',' '\n' <<< "$DEVICES" | tr -d ' ')"

# ---- 清场(仅本命名空间): cmdline 匹配 + davinci 句柄兜底 ----
# spawn 出来的 worker cmdline 不含 vllm 字样, 必须按 davinci fd 兜底,
# 否则 kill -9 wrapper 后 worker 残留占 HBM(night1125 同款教训)
clean_local() {
  for pat in '[r]un_d2_w2a8_graph' '[v]llm.entrypoints'; do
    for p in $(ps -eo pid,cmd | awk -v pat="$pat" '$0 ~ pat {print $1}'); do kill -9 "$p" 2>/dev/null; done
  done
  sleep 2
  for p in $(ls /proc | grep -E '^[0-9]+$'); do
    ls -l "/proc/$p/fd" 2>/dev/null | grep -q davinci && kill -9 "$p" 2>/dev/null
  done
}

# ---- 组装 eplb 环境 ----
ENVS=(MODEL="$MODEL" DEVICES="$DEVICES" PORT="$PORT" EPLB_MODE="$MODE" PROF_DIR="$GDIR/profiling")
if [[ "$MODE" != "off" ]]; then
  ENVS+=(EPLB_OPTIONS='{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}')
  if [[ "$PLAN" == "real" ]]; then
    ENVS+=(EPLB_MIGRATE=1 EPLB_MIGRATE_UNSAFE=1)
  fi
fi

fail() { log "FAILED: $*"; touch "$GDIR/.failed"; exit 1; }

# ---- 引擎 wedge 快速检测: 后台跑命令, 每 20s 查 serve.log 的挂起签名 ----
# (shm_broadcast 警告在 wedge 发生 ~60s 后才出现; 检测到即杀命令返回 42,
#  避免空等 warmup 900s + press 1200s 超时。仅在 smoke 后阶段使用 — 编译期
#  该警告可能是良性慢, 不查)
run_with_wedge_guard() {
  local logf=$1; shift
  "$@" > "$logf" 2>&1 &
  local cmdpid=$!
  while kill -0 "$cmdpid" 2>/dev/null; do
    if grep -aq "No available shared memory broadcast" "$GDIR/serve.log" 2>/dev/null; then
      kill -9 "$cmdpid" 2>/dev/null; wait "$cmdpid" 2>/dev/null
      return 42
    fi
    sleep 20
  done
  wait "$cmdpid"
}

# ============ 0. 基线 HBM + 清场 ============
clean_local; sleep 3
BASE_HBM=()
for d in "${DEVS[@]}"; do BASE_HBM+=("$(hbm_of "$d")"); done
log "HBM 基线: cards=[${DEVS[*]}] hbm=[${BASE_HBM[*]}] (MB)"

# ============ 1. 起服 ============
cd "$REPO"
env "${ENVS[@]}" nohup bash tools/eplb/serve/run_d2_w2a8_graph.sh > "$GDIR/serve.log" 2>&1 &
SERVE_WRAPPER=$!
log "serve wrapper pid=$SERVE_WRAPPER mode=$MODE plan=$PLAN"

READY=0
for i in $(seq 1 40); do
  curl -s --max-time 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { READY=1; log "READY after ${i}x15s"; break; }
  grep -qm1 'Traceback\|\[D2\] stopping' "$GDIR/serve.log" 2>/dev/null && break
  sleep 15
done
[[ "$READY" == "1" ]] || fail "serve 未就绪(见 serve.log)"

# ============ 2. 冒烟(崩溃门禁; 减层模型输出乱码, 不评正确性) ============
SMOKE=$(curl -s --max-time 120 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv","messages":[{"role":"user","content":"1+1=?"}],"max_tokens":16,"stream":false}')
echo "$SMOKE" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["choices"], "no choices"' 2>/dev/null \
  || fail "smoke 失败: $SMOKE"
log "smoke ok"

# ============ 3. warmup(图回放/编译缓存/首个 eplb cycle; 带 wedge 守卫) ============
cd "$BENCH"
run_with_wedge_guard "$GDIR/warmup.log" timeout 900 ais_bench \
  --models vllm_api_stream_chat --datasets "$DATASET" \
  --debug --summarizer default_perf --mode perf --num-prompts "$WARMUP_PROMPTS" \
  --host-port "$PORT"
RC=$?
if [[ "$RC" == "42" ]]; then
  grep -a "install mismatch\|mp-eplb" "$GDIR/serve.log" | tail -10 > "$GDIR/wedge_evidence.log" 2>/dev/null
  fail "warmup 期间引擎 wedge(挂起签名+证据见 wedge_evidence.log)"
fi
log "warmup rc=$RC"

# ============ 4. profiling 压测(带 wedge 守卫) ============
curl -s --max-time 120 -X POST "http://127.0.0.1:$PORT/start_profile" >/dev/null && log "prof on"
run_with_wedge_guard "$GDIR/press_prof.log" timeout 1200 ais_bench \
  --models vllm_api_stream_chat --datasets "$DATASET" \
  --debug --summarizer default_perf --mode perf --num-prompts "$NUM_PROMPTS" \
  --host-port "$PORT"
RC=$?
if [[ "$RC" == "42" ]]; then
  grep -a "install mismatch\|mp-eplb" "$GDIR/serve.log" | tail -10 > "$GDIR/wedge_evidence.log" 2>/dev/null
  fail "press 期间引擎 wedge(证据见 wedge_evidence.log)"
fi
log "press rc=$RC"
curl -s --max-time 300 -X POST "http://127.0.0.1:$PORT/stop_profile" >/dev/null && log "prof off"
# trace 落盘守门: 数量先升后稳
PREV=-1
for i in $(seq 1 20); do
  N=$(find "$GDIR/profiling" -type f 2>/dev/null | wc -l)
  (( N == PREV && N > 0 )) && { log "traces 稳定: $N"; break; }
  PREV=$N; sleep 15
done
log "traces=$(find "$GDIR/profiling" -type f 2>/dev/null | wc -l)"

# ============ 5. 归档 ============
grep -a "\[mp-eplb\]" "$GDIR/serve.log" > "$GDIR/mp_eplb_cycles.log" 2>/dev/null || true
python3 "$REPO/tools/eplb/collect/eplb_tools/mp_cycle_summary.py" \
  --input "$GDIR/mp_eplb_cycles.log" --output "$GDIR/mp_eplb_load_summary.txt" 2>/dev/null || true
# 客户端指标行(ais_bench 表格, '│' 分割: $4=Average ... $10=P99)
parse_metric() { grep -a "│ $2 " "$GDIR/$1" 2>/dev/null | head -1 | awk -F'│' -v f="$3" '{gsub(/^ +| +$/,"",$f); print $f}'; }
{
  echo "tag=$TAG mode=$MODE plan=$PLAN"
  echo "TPOT_avg=$(parse_metric press_prof.log TPOT 4)"
  echo "TPOT_p99=$(parse_metric press_prof.log TPOT 10)"
  echo "ITL_avg=$(parse_metric press_prof.log ITL 4)"
  echo "ITL_p90=$(parse_metric press_prof.log ITL 9)"
  echo "ITL_p99=$(parse_metric press_prof.log ITL 10)"
  echo "TTFT_avg=$(parse_metric press_prof.log TTFT 4)"
  echo "OutputTokThru=$(parse_metric press_prof.log OutputTokenThroughput 4)"
  echo "traces=$(find "$GDIR/profiling" -type f 2>/dev/null | wc -l)"
  echo "mp_eplb_lines=$(wc -l < "$GDIR/mp_eplb_cycles.log" 2>/dev/null || echo 0)"
} > "$GDIR/metrics.txt"
cat "$GDIR/metrics.txt" | tee -a "$OUT/summary_groups.log"

# ============ 6. 清场 + HBM 回落守门 ============
clean_local; sleep 10
for i in $(seq 1 36); do
  HIGH=0
  for j in "${!DEVS[@]}"; do
    NOW=$(hbm_of "${DEVS[$j]}")
    (( NOW > ${BASE_HBM[$j]} + 2000 )) && HIGH=$((HIGH+1))
  done
  (( HIGH == 0 )) && { log "HBM 回落 ok"; break; }
  (( i == 36 )) && log "警告: HBM 未完全回落(高占用 $HIGH 卡), 继续但可能有泄漏"
  sleep 20
done
touch "$GDIR/.done"
log "DONE"
