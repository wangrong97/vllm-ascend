#!/usr/bin/env bash
# aisbench_eplb_test.sh — 混精 EPLB 三组对比测试(标准 ais_bench 工具版, 2026-12-07)
#
# 数据源: aisbench_auto_tools_prefix(GitHub 1d638ca)构造的定长 GSM8K 数据集
#         (in1024/num1319, 原始 1319 题重复/截取, tokenizer=DeepSeek-V4-Flash)
# 三组:   off(基线) / dyn(swap-only) / rep(冗余复制, R_vq2=4/R_mx4=4)
# 每组:   清场 → PD 起服(dp4ep4, proxy :8000) → aisbench chat 流式压测 →
#         快照 aisbench_result.csv 行 + 提取 [mp-eplb] 周期日志 → 清场
# 输出:   output/aisbench_eplb_<时间戳>/{summary.csv, off|dyn|rep/}
#
# 用法:
#   bash aisbench_eplb_test.sh [batch] [data_num] [input_len] [output_len]
#   默认: 32 1319 1024 512
# 环境注入:
#   MODES="off dyn rep"          只跑部分组
#   EPLB_MIGRATE_BATCH=8         rep 组迁移切片(默认 0=单边界批量提交)
#   SKIP_SERVE_GATE=1            跳过 host load 门禁(不建议)

set -uo pipefail
REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
AIS=/mnt/share/w00608002/work/eplb/aisbench_auto_tools_git
MODEL=${MODEL:-/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103}
MODES=${MODES:-"off dyn rep"}
MIGRATE_BATCH=${EPLB_MIGRATE_BATCH:-0}

BATCH=${1:-32}
DATA_NUM=${2:-1319}
IN_LEN=${3:-1024}
OUT_LEN=${4:-512}

OUT=/mnt/share/w00608002/work/eplb/output/aisbench_eplb_$(date +%m%d_%H%M)
mkdir -p "$OUT"
log(){ echo "[ais-eplb][$(date '+%F %T')] $*" | tee -a "$OUT/run.log"; }

SWAP_OPTS='{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'
REP_OPTS=$(python3 -c "
import json
o=json.loads('$SWAP_OPTS'); o.update(R_vq2=4, R_mx4=4, migrate_batch=$MIGRATE_BATCH)
print(json.dumps(o, separators=(',',':')))")

hbm_all(){ npu-smi info 2>/dev/null | grep -oE "[0-9]+ +/ 98304" | awk '{print $1}'; }
clean_npu(){
  for pat in '[r]un_pd_w2a8' '[l]oad_balance_proxy' '[v]llm.entrypoints' '[a]is_bench'; do
    for p in $(ps -eo pid,cmd | grep -E "$pat" | awk '{print $1}'); do kill -9 "$p" 2>/dev/null; done
  done
  sleep 3
  for p in $(ls /proc | grep -E '^[0-9]+$'); do ls -l "/proc/$p/fd" 2>/dev/null | grep -q davinci && kill -9 "$p" 2>/dev/null; done
}
wait_hbm(){
  for i in $(seq 1 30); do
    local high=0; while read -r mb; do (( mb > 6500 )) && high=$((high+1)); done < <(hbm_all)
    (( high == 0 )) && return 0; sleep 20
  done
  log "警告: HBM 未完全回落, 继续"
}
host_load(){ awk '{print $1, $2, $3}' /proc/loadavg; }

# ---- host load 门禁(2026-12-02 教训: 跨容器污染使数据作废) ----
if [[ "${SKIP_SERVE_GATE:-0}" != "1" ]]; then
  L15=$(awk '{print int($3)}' /proc/loadavg)
  if (( L15 > 50 )); then
    log "host 15min load=$L15 > 50, 外部负载高, 数据可信度存疑; 5s 后继续(设 SKIP_SERVE_GATE=1 跳过此提醒)"
    sleep 5
  fi
fi

run_group(){
  local name=$1 opts=$2
  local g="$OUT/$name"; mkdir -p "$g"
  log "==== $name 开始 (conc=$BATCH opts=${opts:-off}) load=$(host_load) ===="
  clean_npu; sleep 5; wait_hbm

  local envs=(MODEL_P="$MODEL" MODEL_D="$MODEL")
  if [[ -n "$opts" ]]; then envs+=(EPLB_MODE=dynamic EPLB_OPTIONS="$opts"); fi
  ( cd "$REPO" && env "${envs[@]}" nohup bash tools/eplb/serve/run_pd_w2a8_eager_graph.sh --with-proxy > "$g/pd.log" 2>&1 & )

  local ok=0
  for i in $(seq 1 90); do
    local P D PR
    P=$(curl -s --max-time 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    D=$(curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    PR=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    [[ "$P$D$PR" == "111" ]] && { ok=1; log "$name READY (${i}x20s)"; break; }
    grep -qm1 'one instance exited' "$g/pd.log" 2>/dev/null && break
    (( i % 5 == 0 )) && log "$name 起服等待 ${i}/90 (P$P D$D PR$PR)"
    sleep 20
  done
  if [[ "$ok" != "1" ]]; then
    log "$name 起服失败(留样 $g/pd.log)"; touch "$g/.failed"; clean_npu; return 1
  fi

  # aisbench 压测(chat 流式; 数据集已生成则直接复用)
  log "$name: aisbench 压测 in=$IN_LEN out=$OUT_LEN num=$DATA_NUM conc=$BATCH"
  ( cd "$AIS" && timeout 3600 python3 aisbench_test.py \
      --input_len "$IN_LEN" --output_len "$OUT_LEN" --data_num "$DATA_NUM" \
      --concurrency "$BATCH" --npu_num 8 > "$g/aisbench_run.log" 2>&1 )
  local rc=$?
  log "$name: aisbench rc=$rc"

  # 结果快照: csv 最后一行 + aisbench 日志 + mp-eplb 周期
  cp "$AIS/aisbench_result.csv" "$g/aisbench_result.csv" 2>/dev/null
  cp "$AIS/aisbench.log" "$g/aisbench.log" 2>/dev/null
  grep -a "\[mp-eplb\]" "$g/pd.log" > "$g/mp_eplb_cycles.log" 2>/dev/null || true
  if [[ "$name" != "off" ]]; then
    local planned applied underrun
    planned=$(grep -ac "planned.*moves=[1-9]" "$g/pd.log" 2>/dev/null || echo 0)
    applied=$(grep -acE "migrate.*(layer|batch).*applied=[1-9]" "$g/pd.log" 2>/dev/null || echo 0)
    underrun=$(grep -ac "install UNDERRUN\|install oversized\|install skipped" "$g/pd.log" 2>/dev/null || echo 0)
    echo "planned_lines=$planned applied_lines=$applied install_warnings=$underrun" > "$g/migration_gate.txt"
    log "$name 搬运确认: planned=$planned applied=$applied 安装告警=$underrun"
  fi
  local tpot
  tpot=$(python3 -c "
import csv
rows=list(csv.DictReader(open('$g/aisbench_result.csv')))
r=rows[-1] if rows else {}
print(r.get('TPOT avg','?'))" 2>/dev/null || echo '?')
  log "$name 完成: TPOT=${tpot}ms load_end=$(host_load)"
  clean_npu
  touch "$g/.done"
}

# ---- 主流程 ----
log "aisbench 混精 EPLB 三组对比: batch=$BATCH data=$DATA_NUM in=$IN_LEN out=$OUT_LEN migrate_batch=$MIGRATE_BATCH"
log "工具: $AIS (HEAD 1d638ca); serve: $REPO/tools/eplb/serve/run_pd_w2a8_eager_graph.sh"

for m in $MODES; do
  case "$m" in
    off) run_group off "" ;;
    dyn) run_group dyn "$SWAP_OPTS" ;;
    rep) run_group rep "$REP_OPTS" ;;
    *) log "未知模式 $m, 跳过" ;;
  esac
done

# ---- 汇总 ----
log "==== 汇总 ===="
{
  echo "group,tpot_avg_ms,ttft_avg_ms,output_throughput,e2e_throughput,install_warnings"
  for m in $MODES; do
    g="$OUT/$m"
    [[ -f "$g/aisbench_result.csv" ]] || { echo "$m,?,?,?,?,?"; continue; }
    python3 -c "
import csv
rows=list(csv.DictReader(open('$g/aisbench_result.csv')))
r=rows[-1] if rows else {}
w='?'
try: w=open('$g/migration_gate.txt').read().strip().split('install_warnings=')[-1]
except Exception: pass
print(','.join(['$m', str(r.get('TPOT avg','?')), str(r.get('TTFT avg','?')),
  str(r.get('output_throughput','?')), str(r.get('E2E_throughput','?')), str(w)]))"
  done
} | tee "$OUT/summary.csv"
log "全部完成; 明细: $OUT"
