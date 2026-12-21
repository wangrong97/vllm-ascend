#!/usr/bin/env bash
# prof3_groups_1204.sh — b32 三组(off/dyn/rep) profiling 采集(2026-12-04)
# 复刻 prof_b32(collect.log [prof3])流程: 每组 起服 → start_profile P+D →
# GSM8K 压测 → stop_profile → 等 trace 落盘 → 归档 → 清场 → 下一组
# 与 prof_b32 的差异: GSM8K 300 条(原约 400);rep 用瘦身配置 R_vq2=4/R_mx4=4
set -uo pipefail
export MP_EPLB_HCCL_WINDOW=0  # 与 night_mod_1128 一致: gloo 窗口路径

REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
OUT=${OUT:-/mnt/share/w00608002/work/eplb/output/night_mod_1201/prof_b32_1204}
MODEL=${MODEL:-/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103}
DATASET=${DATASET:-/mnt/share/w00608002/work/benchmark/ais_bench/datasets/gsm8k/test.jsonl}
N_PROMPTS=${N_PROMPTS:-300}
CONC=${CONC:-32}
OUT_TOK=${OUT_TOK:-512}
PROF_WITH_STACK=${PROF_WITH_STACK:-true}
PROF_GROUPS=${PROF_GROUPS:-"off dyn rep"}  # 注意不能用 GROUPS: bash 内置数组(用户组ID)
mkdir -p "$OUT"
log() { echo "[prof3][$(date '+%T')] $*" | tee -a "$OUT/collect.log"; }

clean_npu() {
  for pat in '[r]un_pd_w2a8' '[l]oad_balance_proxy' '[v]llm.entrypoints' '[f]ixedlen_gsm8k'; do
    for p in $(ps -eo pid,cmd | awk -v pat="$pat" '$0 ~ pat {print $1}'); do kill -9 "$p" 2>/dev/null; done
  done
  sleep 3
  for p in $(ls /proc | grep -E '^[0-9]+$'); do
    ls -l "/proc/$p/fd" 2>/dev/null | grep -q davinci && kill -9 "$p" 2>/dev/null
  done
}

wait_hbm() {  # 等 8 卡回基线(≤6.5GB), 之后额外静置 90s 等 HCCL/驱动链路沉降(12-04 教训: 507018)
  for i in $(seq 1 30); do
    local high=0
    while read -r mb; do (( mb > 6500 )) && high=$((high+1)); done < <(npu-smi info 2>/dev/null | grep -oE "[0-9]+ +/ 98304" | awk '{print $1}')
    (( high == 0 )) && { log "HBM 基线 OK, 静置 90s 等链路沉降"; sleep 90; return 0; }
    sleep 20
  done
  log "警告: HBM 未完全回落, 继续"
}

run_group() {  # $1 tag  $2 eplb_options(""=off)
  local tag=$1 opts=$2
  local gdir="$OUT/$tag"
  [[ -f "$gdir/.done" ]] && { log "跳过 $tag(已 .done)"; return 0; }
  mkdir -p "$gdir/profiling/P" "$gdir/profiling/D"
  log "==== $tag 开始(opts=${opts:-off}) ===="
  clean_npu; sleep 5; wait_hbm
  local envs=(MODEL_P="$MODEL" MODEL_D="$MODEL"
              PROF_DIR_P="$gdir/profiling/P" PROF_DIR_D="$gdir/profiling/D"
              PROF_WITH_STACK="$PROF_WITH_STACK")
  if [[ "$tag" != "off" ]]; then
    envs+=(EPLB_MODE=dynamic EPLB_OPTIONS="$opts")
  fi
  ( cd "$REPO" && env "${envs[@]}" nohup bash tools/eplb/serve/run_pd_w2a8_eager_graph.sh --with-proxy \
      > "$gdir/pd.log" 2>&1 & )
  local ok=0
  for i in $(seq 1 90); do
    local P D PR
    P=$(curl -s --max-time 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    D=$(curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    PR=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    [[ "$P$D$PR" == "111" ]] && { ok=1; log "$tag READY (${i}x20s)"; break; }
    grep -qm1 'one instance exited' "$gdir/pd.log" 2>/dev/null && break
    (( i % 5 == 0 )) && log "$tag 起服等待 ${i}/90 (P$P D$D PR$PR)"
    sleep 20
  done
  if [[ "$ok" != "1" ]]; then log "$tag 起服失败(留样)"; touch "$gdir/.failed"; clean_npu; return 1; fi

  # 开 profiling(P/D 各自的 9001/9002)
  log "$tag: start_profile P+D"
  curl -s --max-time 120 -X POST http://127.0.0.1:9001/start_profile >/dev/null && log "P prof on"
  curl -s --max-time 120 -X POST http://127.0.0.1:9002/start_profile >/dev/null && log "D prof on"

  # 压测(profiling 下 ~+25% TPOT, 300 题预算 20 分钟)
  timeout 1200 python3 "$REPO/tools/eplb/eval/fixedlen_gsm8k_client.py" \
    --endpoint http://127.0.0.1:8000 --model dsv --tokenizer "$MODEL" \
    --dataset "$DATASET" \
    --input-tokens 0 --max-tokens "$OUT_TOK" --concurrency "$CONC" \
    --num-prompts "$N_PROMPTS" --out "$gdir" --tag prof > "$gdir/press_prof.log" 2>&1
  log "$tag: 压测 rc=$? → stop_profile"
  curl -s --max-time 300 -X POST http://127.0.0.1:9001/stop_profile >/dev/null && log "P prof off"
  curl -s --max-time 300 -X POST http://127.0.0.1:9002/stop_profile >/dev/null && log "D prof off"

  # 等 trace 落盘(8 rank, 最长 10 分钟, 计数稳定即收)
  local last=-1 stable=0
  for i in $(seq 1 20); do
    local n; n=$(find "$gdir/profiling" -type f 2>/dev/null | wc -l)
    (( n == last )) && stable=$((stable+1)) || stable=0
    (( n >= 8 && stable >= 2 )) && { log "$tag: traces=$n/8"; break; }
    last=$n; sleep 30
  done
  grep -a "\[mp-eplb\]" "$gdir/pd.log" > "$gdir/mp_eplb_cycles.log" 2>/dev/null || true
  if [[ "$tag" != "off" ]]; then
    local planned applied
    planned=$(grep -ac "planned.*moves=[1-9]" "$gdir/pd.log" 2>/dev/null || echo 0)
    applied=$(grep -acE "migrate.*(layer|batch).*applied=[1-9]" "$gdir/pd.log" 2>/dev/null || echo 0)
    echo "planned_lines=$planned applied_lines=$applied" > "$gdir/migration_gate.txt"
    log "$tag 搬运确认: planned=$planned applied=$applied"
  fi
  log "$tag: 完成, profiling=$(du -sh "$gdir/profiling" 2>/dev/null | cut -f1)"
  touch "$gdir/.done"
  clean_npu
}

SWAP_OPTS='{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'
REP_OPTS='{"K":8,"R_vq2":4,"R_mx4":4,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'

for g in $PROF_GROUPS; do
  case "$g" in
    off) run_group off "" ;;
    dyn) run_group dyn "$SWAP_OPTS" ;;
    rep) run_group rep "$REP_OPTS" ;;
  esac
done
log "全部组处理完毕"
