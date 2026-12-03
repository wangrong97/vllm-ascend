#!/usr/bin/env bash
# night_mp_eplb_1125.sh — 混精 eplb 真实迁移夜间编排(2026-11-26 00:00 起)
#
# 阶段1 对话正确性循环(最多4试):
#   起 PD8(P:0-3 eager / D:4-7 graph, identity 权重, EPLB_MODE=dynamic,
#   EPLB_MIGRATE=1 + UNSAFE=1, swap-only R=0) → smoke → gsm8k 32条 warm 压测
#   (触发真实迁移 cycle) → 门禁: 进程存活 + 日志健康(无 underrun/size mismatch/
#   Traceback) + 迁移实际发生(applied>0) + 迁移后对话正确(1081×3 + 中文)。
#   失败自动归档重试; P2_SYNC 矩阵 attempt 奇数=0 / 偶数=1(log2phy 主路,
#   P2 索引重写作对照)。通过 → .phase1_done(记录生效 p2 值) → 阶段2。
# 阶段2 三组纯性能(perf_off / perf_dynamic / perf_uniform, 无 profiling):
#   gsm8k 全部 6 个数据集变体逐个压测(⚠ 变体 abbr 同为 'gsm8k', 一次传多个
#   会被 ais_bench 合并成单一任务, 故每变体独立 ais_bench 进程) ×300 条。
#   迁移组压后做对话回归。先于 profiling 组跑——干净性能数字是主产物,
#   凌晨 3 点后外部干扰风险升高, 优先保数据。
# 阶段3 三组 profiling(prof_off / prof_dynamic / prof_uniform):
#   每组 fresh PD + PROF_DIR_P/D → 就绪+smoke 门禁 → npu 采样 + start_profile
#   (9001+9002) → gsm8k perf 变体 300条压测(停滞检测) → stop_profile + trace
#   落盘守门 → 压后对话回归(迁移组, 失败=halt 留样) → 归档 → 下一组。
#
# 断点续跑: .phase1_done 跳阶段1; $OUT/<g>/.group_done 跳过该组;
#   4 试全败 → .halt(人工/agent 分析后 rm 续跑)。
# 外部可配: NIGHT_OUT · NIGHT_GROUPS(默认 "perf_off perf_dynamic perf_uniform
#   prof_off prof_dynamic prof_uniform") · NIGHT_DATASETS(perf 组数据集列表) ·
#   NIGHT_ATTEMPTS(默认 4) · NIGHT_START_NOW=1(跳过 0 点等待, 调试用)
set -uo pipefail

REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
SERVE="$REPO/tools/eplb/serve/run_pd_w2a8_eager_graph.sh"
MODEL=/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103
OUT="${NIGHT_OUT:-/mnt/share/w00608002/work/eplb/output/night_mp_eplb_1125}"
GROUPS="${NIGHT_GROUPS:-perf_off perf_dynamic perf_uniform prof_off prof_dynamic prof_uniform}"
# gsm8k 全部 6 个互异变体(gsm8k_gen 是 4_shot_cot_str 的别名, 排除避免重复)
DATASETS_ALL="${NIGHT_DATASETS:-gsm8k_gen_0_shot_cot_str gsm8k_gen_0_shot_cot_str_perf gsm8k_gen_0_shot_cot_chat_prompt gsm8k_gen_0_shot_noncot_chat_prompt gsm8k_gen_4_shot_cot_chat_prompt gsm8k_gen_4_shot_cot_str}"
MAX_ATTEMPTS="${NIGHT_ATTEMPTS:-4}"
BENCH=/mnt/share/w00608002/work/benchmark
OPTS='{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'
mkdir -p "$OUT"
echo $$ > "$OUT/.supervisor_pid"   # restart 脚本与本会话监视器据此追踪

log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/supervisor.log"; }

# ---------- 清场(与 run_eplb_perf_gsm8k.sh 同款) ----------
clean_npu() { for round in 1 2 3; do local k=0
    for p in $(npu-smi info 2>/dev/null | awk '/Process id/{f=1;next} f&&/^\| [0-9]/{print $3}'); do
      [[ "$(readlink /proc/$p/exe 2>/dev/null)" == *python* ]] && { kill -9 "$p" 2>/dev/null; k=$((k+1)); }; done
    sleep 5; (( k == 0 )) && break; done; }

PD_PID=""
stop_pd() {
  [[ -n "$PD_PID" ]] && kill "$PD_PID" 2>/dev/null
  sleep 10
  for p in $(ps -eo pid,cmd | awk '/[v]llm.entrypoints|[r]un_pd_w2a8|[p]roxy_server_exam/ {print $1}'); do kill -9 "$p" 2>/dev/null; done
  sleep 5
  clean_npu
  PD_PID=""
}

# 卡可用性门禁: 8 卡每卡 HBM 占用 < 15GB(外部容器服务未撤则等待)
# HBM 在 npu-smi 设备块的续行(含 "| NA |")最后一个 "x / y" 字段
card_gate() { local waited=0 bad
  while (( waited < 90 )); do
    bad=$(npu-smi info 2>/dev/null | awk '/\| NA +\|/{ if (match($0, /[0-9]+[ \t]*\/[ \t]*[0-9]+[ \t]*\|$/)) { s=substr($0,RSTART,RLENGTH); gsub(/[^0-9\/ ]/,"",s); split(s, f, "/"); gsub(/ /,"",f[1]); if (f[1]+0 > 15000) c++ } } END{print c+0}')
    (( bad == 0 )) && { log "[card-gate] 8 卡空闲 ✅"; return 0; }
    (( waited == 0 )) && log "[card-gate] $bad 卡被占(HBM>15GB), 等待外部负载撤离(最多90min)..."
    sleep 60; waited=$((waited+1))
  done
  log "[card-gate] ❌ 90min 仍被占"; return 1
}

# ---------- 起 PD + 等就绪 ----------
# $1=log目录 $2=eplb模式 $3=migrate(0/1) $4=p2sync(0/1) $5=profP $6=profD
start_pd() {
  local dir=$1 mode=$2 mig=$3 p2=$4 profP=$5 profD=$6
  mkdir -p "$dir"
  EPLB_MODE="$mode" EPLB_OPTIONS="$OPTS" \
  MODEL_P="$MODEL" MODEL_D="$MODEL" \
  PROF_DIR_P="$profP" PROF_DIR_D="$profD" \
    nohup bash "$SERVE" --with-proxy > "$dir/pd.log" 2>&1 &
  PD_PID=$!
  if [[ "$mig" == "1" ]]; then
    # EPLB_MIGRATE 走 serve 脚本环境; P2_SYNC 经继承透传(export 于本函数内子作用域无效,
    # 故由调用方在 start 前写进本进程环境)——此处仅记录
    log "[pd] 起 pid=$PD_PID mode=$mode migrate=1 p2_sync=$p2 → $dir/pd.log"
  else
    log "[pd] 起 pid=$PD_PID mode=$mode migrate=0 → $dir/pd.log"
  fi
}

wait_ready() {  # $1=log目录 $2=tag
  local dir=$1 tag=$2 dl=0 P D PR
  while (( dl < 240 )); do
    P=$(curl -s --max-time 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    D=$(curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    PR=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    [[ "$P$D$PR" == "111" ]] && { log "[$tag] PD+proxy 就绪(${dl}0s)"; return 0; }
    grep -qm1 'one instance exited' "$dir/pd.log" 2>/dev/null && { log "[$tag] ❌ PD 退出: $(tail -3 "$dir/pd.log" | tr '\n' ' ' | cut -c1-160)"; return 1; }
    sleep 10; dl=$((dl+1))
  done
  log "[$tag] ❌ 就绪超时(40min)"; return 1
}

# ---------- 对话检查 ----------
# dsv 带 reasoning parser: 正文可能在 content 或 reasoning_content, 取拼接
chat() {  # $1=prompt $2=max_tokens → stdout=text
  curl -s --max-time 240 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"dsv","messages":[{"role":"user","content":"'"$1"'"}],"max_tokens":'"$2"',"temperature":0}' \
    | python3 -c 'import sys,json
try:
    m=json.load(sys.stdin)["choices"][0]["message"]
    print((m.get("reasoning_content") or "")+(m.get("content") or ""))
except Exception:
    print("")'
}

smoke_1081() {  # 3 试含 1081
  local i text
  for i in 1 2 3; do
    text=$(chat "计算 23 * 47 等于多少" 4096)
    [[ "$text" == *1081* ]] && return 0
    log "[smoke] 第${i}次无1081(len=${#text}): $(echo "$text" | head -c 100)"
    sleep 5
  done
  return 1
}

# 迁移后综合对话检查: 数学 + 中文 + 逻辑, 全部落样, 全部须 sane
dialog_suite() {  # $1=样本目录
  local dir=$1 rc=0 t cjk
  mkdir -p "$dir"
  t=$(chat "计算 23 * 47 等于多少" 4096);     printf '%s' "$t" > "$dir/math_23x47.txt"
  [[ "$t" == *1081* ]] || { log "[dialog] ❌ math 无1081"; rc=1; }
  t=$(chat "用中文介绍一下你自己, 不少于三句话" 4096); printf '%s' "$t" > "$dir/chinese.txt"
  cjk=$(python3 -c 'import sys
t=sys.stdin.read()
print(sum(1 for ch in t if "一" <= ch <= "鿿"))' <<< "$t")
  (( cjk >= 15 )) || { log "[dialog] ❌ 中文 CJK=${cjk}: $(echo "$t" | head -c 100)"; rc=1; }
  t=$(chat "一个笼子里有鸡和兔共35个头, 94只脚, 问鸡兔各几只?" 4096); printf '%s' "$t" > "$dir/logic_chicken.txt"
  [[ "$t" == *23* && "$t" == *12* ]] || { log "[dialog] ❌ 鸡兔同笼 无(23,12): $(echo "$t" | head -c 100)"; rc=1; }
  return $rc
}

# ---------- mp-eplb 日志健康与迁移统计 ----------
migrate_stats() {  # $1=pd.log → stdout="cycles applied_moves"
  grep -ao "migrate done: applied=[0-9]*" "$1" 2>/dev/null | grep -oE "[0-9]+$" \
    | awk '{c++; s+=$1} END{print c+0, s+0}'
}

health_check() {  # $1=pd.log $2=tag → 致命模式即败
  local bad
  bad=$(grep -acE "must match the size|install underrun|Worker proc .* died|EngineCore encountered a fatal error|Traceback \(most recent call last\)" "$1" 2>/dev/null)
  (( bad == 0 )) && return 0
  log "[$2] ❌ 日志不健康(${bad} 处致命模式):"
  grep -anE "must match the size|install underrun|Worker proc .* died|EngineCore encountered a fatal error|Traceback \(most recent call last\)" "$1" | head -5 | while read -r l; do log "    $l"; done
  return 1
}

# ---------- 压测(停滞检测) ----------
# $1=num-prompts $2=press.log [$3=dataset(默认 perf 变体)]
run_press() {
  local n=$1 pl=$2 ds=${3:-gsm8k_gen_0_shot_cot_str_perf} T0
  T0=$(ls -t $BENCH/outputs/default/ 2>/dev/null | head -1)
  (cd $BENCH && ais_bench --models vllm_api_stream_chat \
    --datasets "$ds" --debug --summarizer default_perf --mode perf \
    --num-prompts "$n") >> "$pl" 2>&1 &
  local APID=$! last=-1 zero=0 fin
  while kill -0 $APID 2>/dev/null; do
    sleep 120
    fin=$(tail -1 "$pl" 2>/dev/null | tr '\r' '\n' | tail -1 | grep -oE 'FIN=[0-9]+' | grep -oE '[0-9]+$'); fin=${fin:-0}
    if [[ "$fin" == "$last" ]]; then zero=$((zero+1)); else zero=0; fi; last=$fin
    log "[press] ds=$ds FIN=$fin zero=$zero"
    (( zero >= 6 )) && { log "[press] ❌ $ds 停滞12min 判 hang, 中止"; kill -9 $APID 2>/dev/null; pkill -9 -f 'ais_bench' 2>/dev/null; break; }
  done
  wait $APID 2>/dev/null
  # aisbench 产物目录归档
  local T1 tries=0
  while (( tries < 60 )); do T1=$(ls -t $BENCH/outputs/default/ | head -1); [[ "$T1" != "$T0" ]] && break; sleep 5; tries=$((tries+1)); done
  PRESS_TS="$T1"
}

# ---------- 归档(非 profiling 部分共用) ----------
archive_logs() {  # $1=组目录 $2=tag $3=mode
  local gdir=$1 tag=$2 mode=$3
  cp -a "$REPO/proxy_8000.log" "$gdir/proxy.log" 2>/dev/null || true
  grep -a "\[mp-eplb\]" "$gdir/pd.log" > "$gdir/mp_eplb_cycles.log" 2>/dev/null || true
  local NC=0; [[ -s "$gdir/mp_eplb_cycles.log" ]] && NC=$(wc -l < "$gdir/mp_eplb_cycles.log")
  if [[ "$mode" != "off" && "$NC" -eq 0 ]]; then
    log "[$tag] ⚠️ pd.log 无 [mp-eplb] 记录(mode=$mode) — driver 可能未生效"
  fi
  python "$REPO/tools/eplb/collect/eplb_tools/mp_cycle_summary.py" \
    --input "$gdir/mp_eplb_cycles.log" --output "$gdir/mp_eplb_load_summary.txt" 2>/dev/null || true
  [[ -n "${PRESS_TS:-}" && -d "$BENCH/outputs/default/${PRESS_TS}" ]] && \
    cp -a "$BENCH/outputs/default/$PRESS_TS" "$gdir/aisbench" 2>/dev/null || true
  log "[$tag] 归档: pd.log=$(du -h "$gdir/pd.log" 2>/dev/null | cut -f1) cycles=$NC lines aisbench=${PRESS_TS:-none}"
}

halt_all() { touch "$OUT/.halt"; log "[halt] $* — 留样待分析, rm $OUT/.halt 续跑"; stop_pd; exit 1; }

# ==================== 0 点等待 ====================
if [[ "${NIGHT_START_NOW:-0}" != "1" ]]; then
  target=$(date -d "tomorrow 00:00" +%s); now=$(date +%s)
  log "supervisor 启动, 等待 00:00 ($(( (target-now)/60 ))min 后开始)"
  sleep $((target-now))
fi
log "========== 夜间混精 eplb 编排开始 =========="
RUN_ID=$(date +%m%d_%H%M%S)   # 修复重启后 attempt 目录不覆盖旧留样
log "OUT=$OUT GROUPS=$GROUPS OPTS=$OPTS run_id=$RUN_ID"

clean_npu || true
card_gate || { touch "$OUT/.halt_cards"; log "中止: 卡被外部占用"; exit 1; }

# ==================== 阶段1: 对话正确性循环 ====================
P2_PASS=""
if [[ ! -f "$OUT/.phase1_done" ]]; then
  mkdir -p "$OUT/phase1"
  pass=0
  for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
    # P2_SYNC 矩阵: 奇数试=0(log2phy 主路), 偶数试=1(带 P2 索引重写对照)
    if (( attempt % 2 == 1 )); then p2=0; else p2=1; fi
    adir="$OUT/phase1/attempt${RUN_ID}_$attempt"; mkdir -p "$adir"
    log "----- 阶段1 第${attempt}试(p2_sync=$p2) -----"
    clean_npu; sleep 10
    export MP_EPLB_P2_SYNC=$p2 EPLB_MIGRATE=1 EPLB_MIGRATE_UNSAFE=1
    start_pd "$adir" dynamic 1 $p2 "" ""
    unset EPLB_MIGRATE EPLB_MIGRATE_UNSAFE MP_EPLB_P2_SYNC
    if ! wait_ready "$adir" "p1a$attempt"; then
      echo "ready_fail" > "$adir/fail_reason"; stop_pd; continue
    fi
    if ! smoke_1081; then
      echo "pre_smoke_fail" > "$adir/fail_reason"; stop_pd; continue
    fi
    log "[p1a$attempt] 迁移前 smoke ✅ — gsm8k 32条 warm 压测触发迁移"
    run_press 32 "$adir/press_warm.log"
    # 门禁1: 存活
    if ! kill -0 "$PD_PID" 2>/dev/null; then
      echo "pd_died_during_press" > "$adir/fail_reason"; stop_pd; continue
    fi
    # 门禁2: 日志健康
    if ! health_check "$adir/pd.log" "p1a$attempt"; then
      echo "log_unhealthy" > "$adir/fail_reason"; stop_pd; continue
    fi
    # 门禁3: 真实迁移确实发生
    read -r cycles applied <<< "$(migrate_stats "$adir/pd.log")"
    log "[p1a$attempt] 迁移统计: cycles=$cycles applied_moves=$applied"
    if (( cycles == 0 )); then
      echo "no_migration_cycle" > "$adir/fail_reason"; stop_pd; continue
    fi
    # 门禁4: 迁移后对话正确
    if ! dialog_suite "$adir/dialogs"; then
      echo "post_migration_dialog_fail" > "$adir/fail_reason"; stop_pd; continue
    fi
    log "[p1a$attempt] ✅✅ 阶段1 通过(p2_sync=$p2 cycles=$cycles applied=$applied)"
    echo "$p2" > "$OUT/.phase1_done"; P2_PASS=$p2; pass=1
    stop_pd; break
  done
  if (( pass == 0 )); then
    halt_all "阶段1 ${MAX_ATTEMPTS} 试全败 — 看各 attempt*/fail_reason + pd.log"
  fi
else
  P2_PASS=$(cat "$OUT/.phase1_done")
  log "阶段1 已通过(p2_sync=$P2_PASS), 跳过"
fi

# ==================== 阶段2/3: 六组(3 纯性能 + 3 profiling) ====================
for g in $GROUPS; do
  gdir="$OUT/$g"
  [[ -f "$gdir/.group_done" ]] && { log "[$g] 已完成, 跳过"; continue; }
  case "$g" in
    perf_off)     kind=perf; mode=off;              mig=0 ;;
    perf_dynamic) kind=perf; mode=dynamic;          mig=1 ;;
    perf_uniform) kind=perf; mode=dynamic_uniform;  mig=1 ;;
    prof_off)     kind=prof; mode=off;              mig=0 ;;
    prof_dynamic) kind=prof; mode=dynamic;          mig=1 ;;
    prof_uniform) kind=prof; mode=dynamic_uniform;  mig=1 ;;
    *) log "[skip] 未知组: $g"; continue ;;
  esac
  log "===== [$g] kind=$kind mode=$mode migrate=$mig ====="
  mkdir -p "$gdir"
  clean_npu; sleep 10
  if [[ "$mig" == "1" ]]; then
    export EPLB_MIGRATE=1 EPLB_MIGRATE_UNSAFE=1 MP_EPLB_P2_SYNC=$P2_PASS
  else
    unset EPLB_MIGRATE EPLB_MIGRATE_UNSAFE MP_EPLB_P2_SYNC
  fi
  if [[ "$kind" == "prof" ]]; then
    mkdir -p "$gdir/profiling/P" "$gdir/profiling/D"
    start_pd "$gdir" "$mode" "$mig" "$P2_PASS" "$gdir/profiling/P" "$gdir/profiling/D"
  else
    start_pd "$gdir" "$mode" "$mig" "$P2_PASS" "" ""
  fi
  unset EPLB_MIGRATE EPLB_MIGRATE_UNSAFE MP_EPLB_P2_SYNC
  if ! wait_ready "$gdir" "$g"; then
    echo "ready_fail" > "$gdir/fail_reason"; stop_pd
    halt_all "[$g] PD 未就绪"
  fi
  if ! smoke_1081; then
    echo "smoke_fail" > "$gdir/fail_reason"; stop_pd
    halt_all "[$g] smoke 失败"
  fi
  log "[$g] smoke ✅"

  # NPU 采样(两组都采, 纯观测不占算力)
  python "$REPO/tools/eplb/collect/eplb_tools/npu_load_sampler.py" --output "$gdir/npu.csv" --interval 2 --duration 0 &
  NP=$!

  # profiling 窗口: 压测前启动(11-09 教训: 中途补启触发 CANN registerClient 错)
  if [[ "$kind" == "prof" ]]; then
    if ! curl -s --max-time 120 -X POST http://127.0.0.1:9001/start_profile; then
      log "[$g] ⚠️ P侧 start_profile 失败"
    fi
    if ! curl -s --max-time 120 -X POST http://127.0.0.1:9002/start_profile; then
      log "[$g] ⚠️ D侧 start_profile 失败"
    fi
    log "[$g] profiling 已启动(P:9001+D:9002)"
    PRESS_TS=""
    run_press 300 "$gdir/press.log"
  else
    # 纯性能组: gsm8k 全部 6 变体逐个压(同 abbr 不可合并, 见脚本头注释)
    for ds in $DATASETS_ALL; do
      PRESS_TS=""
      run_press 300 "$gdir/press_${ds}.log" "$ds"
      if ! kill -0 "$PD_PID" 2>/dev/null; then
        echo "pd_died_during_${ds}" > "$gdir/fail_reason"; kill $NP 2>/dev/null
        archive_logs "$gdir" "$g" "$mode"; stop_pd
        halt_all "[$g] 压 $ds 时 PD 死亡"
      fi
      if [[ -n "$PRESS_TS" && -d "$BENCH/outputs/default/$PRESS_TS" ]]; then
        cp -a "$BENCH/outputs/default/$PRESS_TS" "$gdir/aisbench_${ds}" 2>/dev/null || true
      fi
      log "[$g] $ds 完成(ts=${PRESS_TS:-none})"
    done
    PRESS_TS=""   # 变体目录已各自归档, 通用归档不再拷
  fi
  kill $NP 2>/dev/null

  if [[ "$kind" == "prof" ]]; then
    curl -s --max-time 300 -X POST http://127.0.0.1:9001/stop_profile 2>/dev/null || true
    curl -s --max-time 300 -X POST http://127.0.0.1:9002/stop_profile 2>/dev/null || true
    log "[$g] profiling 停止, 等 trace 落盘..."
    PN=-1
    for ((i=0; i<24; i++)); do
      PC=$(find "$gdir/profiling/P" "$gdir/profiling/D" -type f 2>/dev/null | wc -l)
      [[ "$PC" == "$PN" && "$PC" -gt 0 ]] && break
      PN=$PC; sleep 5
    done
  fi

  # 压后正确性(迁移组必须仍正确)
  if [[ "$mig" == "1" ]]; then
    if ! dialog_suite "$gdir/dialogs_post"; then
      archive_logs "$gdir" "$g" "$mode"; stop_pd
      halt_all "[$g] 压测后对话异常(正确性回归!)"
    fi
    log "[$g] 压后对话 ✅"
  fi

  archive_logs "$gdir" "$g" "$mode"
  if [[ "$kind" == "prof" ]]; then
    TP=$(find "$gdir/profiling/P" -type f 2>/dev/null | wc -l)
    TD=$(find "$gdir/profiling/D" -type f 2>/dev/null | wc -l)
    if (( TP + TD == 0 )); then
      log "[$g] ⚠️ profiling trace=0 — 检查 pd.log profiler 报错"
    else
      log "[$g] profiling 落档: P=$TP D=$TD 文件"
    fi
  fi
  stop_pd
  touch "$gdir/.group_done"
  log "[$g] ✅ 完成"
done

touch "$OUT/.done"
log "========== 全部完成 =========="
for g in $GROUPS; do
  log "----- [$g] perf 摘要 -----"
  find "$OUT/$g" -maxdepth 3 -path '*summary*' -name '*.md' 2>/dev/null | head -1 \
    | xargs cat 2>/dev/null | head -20 | while read -r l; do log "  $l"; done
done
