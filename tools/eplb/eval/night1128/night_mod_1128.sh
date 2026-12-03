#!/usr/bin/env bash
# night_mod_1128.sh — 夜间双实验编排(2026-12-01 00:00 起, 批量提交+逐层冗余引擎)
#
# 实验1: vllm 服务侧并发扫描 batch = 8/16/24/32/48/64
#   每组: off 与 混精eplb 热点专家交换(swap-only, 默认 tau_slow=0.05: 有真实失衡(>5%)才搬运)
#   每组两遍(防波动, 同一 serve 连续两轮 press), 定长输入128/输出512(ignore_eos)
# 实验2: 固定 batch=32, 规划周期 heat_steps = 100/500/1000/1500/2000/2500/3000
#   分组/重复同实验1(EPLB_OPTIONS.heat_steps 控制, 基线=两组的 off)
# 全部: 不抓 profiling; GSM8K 全量300条内容(定长化); PD8 分离;
#   每组从日志确认 plan/搬运生效(planned moves>0 且 applied>0 → gate 记录);
#   完成后绘图: TPOT/吞吐 vs batch / vs heat_steps(两 rep 均值±range) + SUMMARY.md
#
# 断点续跑: 组目录 .done 跳过。输出: output/night_mod_1201/
set -uo pipefail
export MP_EPLB_HCCL_WINDOW=0  # 2026-12-01: HCCL 窗口 all_reduce 与 DP padding all_reduce 跨流死锁(默认流排队), 先回退已验证的 gloo 路径

REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
OUT=${OUT:-/mnt/share/w00608002/work/eplb/output/night_mod_1201}
MODEL=${MODEL:-/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103}
BATCHES=${BATCHES-"8 16 24 32 48 64"}
HEATS=${HEATS-"100 500 1000 1500 2000 2500 3000"}
EXP2_BATCH=${EXP2_BATCH:-32}
IN_TOK=${IN_TOK:-0}
OUT_TOK=${OUT_TOK:-512}
N_PROMPTS=${N_PROMPTS:-1319}
DATASET=${DATASET:-/mnt/share/w00608002/work/benchmark/ais_bench/datasets/gsm8k/test.jsonl}
mkdir -p "$OUT"
echo $$ > "$OUT/.supervisor_pid"
log() { echo "[night][$(date '+%F %T')] $*" | tee -a "$OUT/supervisor.log"; }

hbm_all() { npu-smi info 2>/dev/null | grep -oE "[0-9]+ +/ 98304" | awk '{print $1}'; }
hbm_of() { hbm_all | awk -v i=$(($1 + 1)) 'NR==i{print $1; exit}'; }

clean_npu() {
  for pat in '[r]un_pd_w2a8' '[l]oad_balance_proxy' '[v]llm.entrypoints' '[f]ixedlen_gsm8k'; do
    for p in $(ps -eo pid,cmd | awk -v pat="$pat" '$0 ~ pat {print $1}'); do kill -9 "$p" 2>/dev/null; done
  done
  sleep 3
  for p in $(ls /proc | grep -E '^[0-9]+$'); do
    ls -l "/proc/$p/fd" 2>/dev/null | grep -q davinci && kill -9 "$p" 2>/dev/null
  done
}

wait_hbm() {  # 等 8 卡回基线(≤6.5GB)
  for i in $(seq 1 30); do
    local high=0
    while read -r mb; do (( mb > 6500 )) && high=$((high+1)); done < <(hbm_all)
    (( high == 0 )) && return 0
    sleep 20
  done
  log "警告: HBM 未完全回落, 继续"
}

run_press() {  # $1 dir $2 tag $3 concurrency — 带总超时+心跳(防卡死)
  local dir=$1 tag=$2 conc=$3
  # 预估: N×~250tok×40ms/并发, ×1.8 余量 +10min 下限
  local tmo=$(( N_PROMPTS * 250 * 40 / (conc * 1000) * 18 / 10 + 600 ))
  (( tmo < 1200 )) && tmo=1200
  python3 "$REPO/tools/eplb/eval/fixedlen_gsm8k_client.py" \
    --endpoint http://127.0.0.1:8000 --model dsv --tokenizer "$MODEL" \
    --dataset "$DATASET" \
    --input-tokens "$IN_TOK" --max-tokens "$OUT_TOK" --concurrency "$conc" \
    --num-prompts "$N_PROMPTS" --out "$dir" --tag "$tag" >> "$dir/press.log" 2>&1 &
  local cpid=$!
  local elapsed=0
  while kill -0 "$cpid" 2>/dev/null; do
    sleep 30; elapsed=$((elapsed + 30))
    # 心跳续活 supervisor.log(guardian 20min 停滞检测的进度信号)
    (( elapsed % 300 == 0 )) && log "press $tag 运行中 ${elapsed}s/${tmo}s"
    (( elapsed >= tmo )) && { log "press $tag 总超时 ${tmo}s, 击杀"; kill -9 "$cpid" 2>/dev/null; return 124; }
  done
  wait "$cpid"; return $?
}

run_group() {  # $1 exp  $2 point(标签)  $3 mode  $4 concurrency  $5 eplb_options(""=off)
  local exp=$1 point=$2 mode=$3 conc=$4 opts=$5
  local gdir="$OUT/$exp/${point}_${mode}"
  [[ -f "$gdir/.done" ]] && { log "跳过 $exp/$point/$mode"; return 0; }
  mkdir -p "$gdir"
  log "==== $exp/$point/$mode 开始 (conc=$conc opts=${opts:-off}) ===="
  clean_npu; sleep 5; wait_hbm
  local envs=(MODEL_P="$MODEL" MODEL_D="$MODEL")
  if [[ "$mode" != "off" ]]; then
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
    [[ "$P$D$PR" == "111" ]] && { ok=1; log "$exp/$point/$mode READY (${i}x20s)"; break; }
    grep -qm1 'one instance exited' "$gdir/pd.log" 2>/dev/null && break
    (( i % 5 == 0 )) && log "$exp/$point/$mode 起服等待 ${i}/90 (P$P D$D PR$PR)"  # 看门狗心跳
    sleep 20
  done
  if [[ "$ok" != "1" ]]; then
    log "$exp/$point/$mode 起服失败(留样)"; touch "$gdir/.failed"; return 1
  fi
  for rep in 1 2; do
    run_press "$gdir" "rep$rep" "$conc"
    log "$exp/$point/$mode rep$rep rc=$? tpot=$(python3 -c "import json;print(json.load(open('$gdir/rep${rep}_summary.json'))['TPOT_ms']['avg'])" 2>/dev/null || echo '?')"
    grep -aq "No available shared memory" "$gdir/pd.log" 2>/dev/null && { log "$exp/$point/$mode rep$rep 引擎 wedge!"; touch "$gdir/.failed"; break; }
  done
  # 搬运生效确认(dyn 组): planned moves>0 且 applied>0
  if [[ "$mode" != "off" ]]; then
    local planned applied
    planned=$(grep -ac "planned.*moves=[1-9]" "$gdir/pd.log" 2>/dev/null || echo 0)
    applied=$(grep -acE "migrate.*(layer|batch).*applied=[1-9]" "$gdir/pd.log" 2>/dev/null || echo 0)
    echo "planned_lines=$planned applied_lines=$applied" > "$gdir/migration_gate.txt"
    log "$exp/$point/$mode 搬运确认: planned=$planned applied=$applied"
  fi
  grep -a "\[mp-eplb\]" "$gdir/pd.log" > "$gdir/mp_eplb_cycles.log" 2>/dev/null || true
  clean_npu
  [[ -f "$gdir/rep2_summary.json" ]] && touch "$gdir/.done" && log "==== $exp/$point/$mode 完成 ====" || { touch "$gdir/.failed"; return 1; }
}

SWAP_OPTS='{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'
REP_OPTS='{"K":8,"R_vq2":4,"R_mx4":4,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'

# ---- 步骤0: 试跑一组混精 eplb 专家交换, 看真实负载 ----
#   rank 失衡 ≥1.05 → 有真实失衡(默认 tau_slow=5% 会触发搬运), 用 GSM8K 原集
#   否则 → 经验法构造虚拟数据集(分块实测 rank 偏向 + 贪心组合逼近 1.9×,
#          实测达成值如实记录; 达成 <1.15 则认为构造无效, 回退原集)
step0_trial() {
  local tdir="$OUT/trial"
  [[ -f "$OUT/.dataset_decided" ]] && { DATASET=$(cat "$OUT/.dataset_decided"); log "步骤0已决策: DATASET=$DATASET"; return 0; }
  # replica 功能已通过阶段R → 冗余搬运已真实生效, 无需构造虚拟数据集
  if [[ -f "$OUT/.replica_success" ]]; then
    log "步骤0: 阶段R replica 已生效, 跳过虚拟数据集构造, 沿用 GSM8K"
    echo "$DATASET" > "$OUT/.dataset_decided"
    return 0
  fi
  mkdir -p "$tdir"
  log "步骤0: 试跑 dyn(b32, GSM8K 400题) 观察真实负载"
  clean_npu; sleep 5; wait_hbm
  ( cd "$REPO" && env MODEL_P="$MODEL" MODEL_D="$MODEL" EPLB_MODE=dynamic EPLB_OPTIONS="$SWAP_OPTS" \
      nohup bash tools/eplb/serve/run_pd_w2a8_eager_graph.sh --with-proxy > "$tdir/pd.log" 2>&1 & )
  local ok=0
  for i in $(seq 1 90); do
    local P D PR
    P=$(curl -s --max-time 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    D=$(curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    PR=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    [[ "$P$D$PR" == "111" ]] && { ok=1; break; }
    (( i % 5 == 0 )) && log "起服等待 ${i}/90 (P$P D$D PR$PR)"  # 看门狗心跳
    sleep 20
  done
  if [[ "$ok" != "1" ]]; then log "步骤0 起服失败, 沿用 GSM8K"; echo "$DATASET" > "$OUT/.dataset_decided"; return 0; fi
  timeout 900 python3 "$REPO/tools/eplb/eval/fixedlen_gsm8k_client.py" \
    --endpoint http://127.0.0.1:8000 --model dsv --tokenizer "$MODEL" \
    --input-tokens "$IN_TOK" --max-tokens "$OUT_TOK" --concurrency 32 \
    --num-prompts 400 --out "$tdir" --tag trial > /dev/null 2>&1 || log "步骤0 试跑超时/失败"
  sleep 5
  local ratio planned applied
  planned=$(grep -ac "planned.*moves=[1-9]" "$tdir/pd.log" 2>/dev/null || echo 0)
  applied=$(grep -acE "migrate.*(layer|batch).*applied=[1-9]" "$tdir/pd.log" 2>/dev/null || echo 0)
  ratio=$(python3 - "$tdir/pd.log" <<'PY'
import re, sys
loads = None
for line in open(sys.argv[1], errors="replace"):
    if "planned" not in line or "rank_loads" not in line: continue
    m = re.search(r"rank_loads=\[([0-9,\s']+)\]", line)
    if m:
        v = [int(x.strip("' ")) for x in m.group(1).split(",")]
        loads = v  # 取最后一个周期
print(f"{max(loads)/(sum(loads)/max(1,len(loads))):.3f}" if loads else "0")  # max/avg = 1/balancedness, 基线口径
PY
)
  log "步骤0 判定: plan提案=${planned}条 搬运执行=${applied}条 rank失衡(max/avg)=${ratio}"
  echo "planned_lines=$planned applied_lines=$applied rank_ratio=$ratio" > "$tdir/migration_gate.txt"
  local decided=0
  if [[ "${planned:-0}" -ge 1 && "${applied:-0}" -ge 1 ]]; then
    log "plan 与热点专家交换均真实生效, 保留 GSM8K 原集"
    decided=1
  else
    log "plan/搬运未真实生效(planned=$planned applied=$applied), 启动虚拟数据集构造(目标 1.9×, 经验法)"
    python3 "$REPO/tools/eplb/eval/night1128/skewed_dataset_builder.py" \
      --pd-log "$tdir/pd.log" --tokenizer "$MODEL" \
      --target-ratio 1.9 --out "$OUT/virtual" >> "$OUT/supervisor.log" 2>&1 || true
    local achieved
    achieved=$(grep -o "achieved=[0-9.]*" "$OUT/virtual/achieved_ratio.txt" 2>/dev/null | cut -d= -f2)
    log "虚拟数据集达成失衡 = ${achieved:-无}"
    if python3 -c "exit(0 if float('${achieved:-0}') >= 1.15 else 1)" 2>/dev/null; then
      DATASET="$OUT/virtual/virtual_dataset.jsonl"
      echo "$DATASET" > "$OUT/.dataset_decided"
      log "采用虚拟数据集: $DATASET (off/dyn 全部同集, 保证配对)"
      decided=1
    fi
  fi
  (( decided )) || { echo "$DATASET" > "$OUT/.dataset_decided"; log "构造无效(达成<1.15), 回退 GSM8K"; }
  clean_npu
}


# ---- 阶段R(最优先): 冗余专家搬运 bring-up, 直到对话正确+fill+分流真实生效 ----
phase_replica() {
  [[ -f "$OUT/.replica_success" ]] && { log "阶段R已通过"; return 0; }
  local ROPTS='{"K":8,"R_vq2":4,"R_mx4":4,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'
  local attempt=0
  while (( attempt < 10 )); do
    attempt=$((attempt + 1))
    local rdir="$OUT/replica/attempt$attempt"
    mkdir -p "$rdir"
    log "阶段R 尝试$attempt/10: 冗余搬运(对话正确+fill+分流)"
    clean_npu; sleep 5; wait_hbm
    ( cd "$REPO" && env MODEL_P="$MODEL" MODEL_D="$MODEL" EPLB_MODE=dynamic EPLB_OPTIONS="$ROPTS" \
        nohup bash tools/eplb/serve/run_pd_w2a8_eager_graph.sh --with-proxy > "$rdir/pd.log" 2>&1 & )
    local ok=0
    for i in $(seq 1 90); do
      local P D PR
      P=$(curl -s --max-time 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
      D=$(curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
      PR=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
      [[ "$P$D$PR" == "111" ]] && { ok=1; break; }
    (( i % 5 == 0 )) && log "起服等待 ${i}/90 (P$P D$D PR$PR)"  # 看门狗心跳
    sleep 20
    done
    if [[ "$ok" != "1" ]]; then log "尝试$attempt 起服失败(留样)"; clean_npu; continue; fi
    # 1) 迁移前对话正确
    python3 "$REPO/tools/eplb/collect/verify_conv.py" 1 > "$rdir/verify_pre.log" 2>&1
    grep -aq "FINAL: 8/8 correct" "$rdir/verify_pre.log" || { log "尝试$attempt 迁移前对话即错(非冗余问题, 留样)"; clean_npu; continue; }
    # 2) 压测驱动周期 → fill 搬运 + 分流
    timeout 1800 python3 "$REPO/tools/eplb/eval/fixedlen_gsm8k_client.py" \
      --endpoint http://127.0.0.1:8000 --model dsv --tokenizer "$MODEL" \
      --dataset /mnt/share/w00608002/work/benchmark/ais_bench/datasets/gsm8k/test.jsonl \
      --input-tokens 0 --max-tokens "$OUT_TOK" --concurrency 32 \
      --num-prompts 300 --out "$rdir" --tag drive > "$rdir/drive.log" 2>&1 || log "尝试$attempt drive 压测超时/失败(rc=$?)"
    sleep 5
    grep -a "\[mp-eplb\]" "$rdir/pd.log" > "$rdir/mp_eplb_cycles.log" 2>/dev/null || true
    local fills rotation
    fills=$(grep -acE "migrate.*(layer|batch).*applied=[1-9]" "$rdir/pd.log" 2>/dev/null || echo 0)
    rotation=$(grep -ac "replica rotation active" "$rdir/pd.log" 2>/dev/null || echo 0)
    log "尝试$attempt: fill搬运=${fills}条 分流激活=${rotation}条"
    # 3) 迁移活跃期对话正确(serve 仍在)
    python3 "$REPO/tools/eplb/collect/verify_conv.py" 1 > "$rdir/verify_post.log" 2>&1
    local post_ok=0; grep -aq "FINAL: 8/8 correct" "$rdir/verify_post.log" && post_ok=1
    log "尝试$attempt: 迁移后对话=${post_ok}/1"
    clean_npu
    if [[ "${fills:-0}" -ge 1 && "${rotation:-0}" -ge 1 && "$post_ok" == "1" ]]; then
      touch "$OUT/.replica_success"; log "阶段R ✓ 尝试$attempt 全部门禁通过(fill+分流+对话正确)"
      return 0
    fi
    log "尝试$attempt 未全过, 归档续试"
    sleep 30
  done
  log "阶段R 10试未全过(现场在 $OUT/replica/), 转入既定实验(rep 组跳过)"
}

phase_replica

# ---- 步骤0: 试跑 + 数据集决策(真实失衡? 虚拟数据集?) ----
step0_trial

# ---- 实验1: 并发扫描 ----
for b in $BATCHES; do
  run_group exp1 "b$b" off "$b" ""
  run_group exp1 "b$b" dyn "$b" "$SWAP_OPTS"
  [ -f "$OUT/.replica_success" ] && run_group exp1 "b$b" rep "$b" "$REP_OPTS"
done

# ---- 实验2: 规划周期扫描(batch 固定) ----
for h in $HEATS; do
  HOPTS=$(echo "$SWAP_OPTS" | sed "s/}/,\"heat_steps\":$h}/")
  run_group exp2 "h$h" off "$EXP2_BATCH" ""
  run_group exp2 "h$h" dyn "$EXP2_BATCH" "$HOPTS"
  [ -f "$OUT/.replica_success" ] && run_group exp2 "h$h" rep "$EXP2_BATCH" "$REP_OPTS"
done

# ---- 补救轮: 瞬态失败的组再给一次机会(.done 跳过, .failed 重试) ----
for round in 1 2; do
  remaining=$(find "$OUT/exp1" "$OUT/exp2" -name .failed 2>/dev/null | wc -l)
  (( remaining == 0 )) && break
  log "补救轮$round: ${remaining} 个失败组重试"
  for b in $BATCHES; do
    run_group exp1 "b$b" off "$b" ""
    run_group exp1 "b$b" dyn "$b" "$SWAP_OPTS"
    [ -f "$OUT/.replica_success" ] && run_group exp1 "b$b" rep "$b" "$REP_OPTS"
  done
  for h in $HEATS; do
    HOPTS=$(echo "$SWAP_OPTS" | sed "s/}/,\"heat_steps\":$h}/")
    run_group exp2 "h$h" off "$EXP2_BATCH" ""
    run_group exp2 "h$h" dyn "$EXP2_BATCH" "$HOPTS"
    [ -f "$OUT/.replica_success" ] && run_group exp2 "h$h" rep "$EXP2_BATCH" "$REP_OPTS"
  done
done

# ---- 汇总 + 绘图 ----
python3 "$REPO/tools/eplb/eval/night1128/plot_night_mod.py" --out "$OUT" >> "$OUT/supervisor.log" 2>&1 || log "绘图失败(可晨间手动重跑)"
remaining=$(find "$OUT/exp1" "$OUT/exp2" -name .failed 2>/dev/null | wc -l)
if (( remaining > 0 )); then
  log "全部完成(含 ${remaining} 个未修复失败组, 详见各 .failed 目录)"
  exit 1
fi
log "全部完成"
exit 0
