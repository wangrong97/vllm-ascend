#!/usr/bin/env bash
# 明晨续跑编排: 等卡空闲 → dynamic(正确性门→profiling) → off → uniform
set -uo pipefail
LOG=/mnt/share/w00608002/work/eplb/output/overnight_pd8_1127.log
OUT=/mnt/share/w00608002/work/eplb/output/eplb_pd8_eplb_1125
exec >> "$LOG" 2>&1
echo "===== overnight start $(date '+%F %T') ====="

clean_all() {
  for p in $(ps -eo pid,cmd | awk '/[r]un_pd_w2a8|[r]un_single_w2a8|[l]oad_balance_proxy|[v]llm.entrypoints/ {print $1}'); do kill -9 "$p" 2>/dev/null; done
  sleep 3
  for p in $(ls /proc | grep -E '^[0-9]+$'); do ls -l /proc/$p/fd 2>/dev/null | grep -q davinci && kill -9 "$p" 2>/dev/null; done
  for port in 29550 29551 9001 9002 20001 20002 20003; do
    pid=$(ss -tlnp 2>/dev/null | grep ":$port " | grep -oE "pid=[0-9]+" | head -1 | cut -d= -f2)
    [[ -n "$pid" ]] && kill -9 "$pid" 2>/dev/null
  done
  sleep 10
}

wait_idle() {  # 8 卡连续空闲 5 分钟(最多等 4 小时)
  local idle=0
  for i in $(seq 1 240); do
    local n; n=$(npu-smi info 2>/dev/null | grep -c "No running processes")
    [[ "$n" == "8" ]] && idle=$((idle+1)) || idle=0
    (( idle >= 5 )) && { echo "[wait_idle] ok at $(date '+%T')"; return 0; }
    sleep 60
  done
  echo "[wait_idle] TIMEOUT"; return 1
}

wait_ready() {  # $1=pd.log $2=base
  for i in $(seq 1 30); do
    local p d pr
    p=$(curl -s --max-time 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    d=$(curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    pr=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    [[ "$p$d$pr" == "111" ]] && { echo "[ready] ${i}x20s"; return 0; }
    tail -n +$(($2+1)) "$1" 2>/dev/null | grep -qm1 'one instance exited' && { echo "[ready] EXITED"; return 1; }
    sleep 20
  done
  echo "[ready] timeout"; return 1
}

mkdir -p $OUT/profiling/{P,D}
clean_all
wait_idle || exit 1

# ── ① dynamic: 起服 → 正确性门 → profiling ──
echo "── [dynamic] launch $(date '+%T')"
clean_all
cd /mnt/share/w00608002/work/eplb/vllm-ascend
BASE=$(wc -l < $OUT/pd.log); echo $BASE > /tmp/pd8_base
MODEL_P=/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103 \
MODEL_D=/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103 \
EPLB_MODE=dynamic EPLB_MIGRATE=1 EPLB_MIGRATE_UNSAFE=1 \
EPLB_OPTIONS='{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}' \
PROF_DIR_P=$OUT/profiling/P PROF_DIR_D=$OUT/profiling/D \
setsid nohup bash tools/eplb/serve/run_pd_w2a8_eager_graph.sh --with-proxy >> $OUT/pd.log 2>&1 < /dev/null &
sleep 30
wait_ready $OUT/pd.log $BASE || { echo "[dynamic] serve failed, skip"; clean_all; }
if curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
  # 先 32 条负载触发迁移
  cd /mnt/share/w00608002/work/benchmark
  timeout 420 ais_bench --models vllm_api_stream_chat --datasets gsm8k_gen_0_shot_cot_str_perf \
    --debug --summarizer default_perf --mode perf --num-prompts 32 > $OUT/press_trigger.log 2>&1
  echo "[dynamic] trigger load rc=$? $(date '+%T')"
  # 正确性门(迁移后)
  if timeout 900 python3 /mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/collect/verify_conv.py 4 > $OUT/verify_dynamic.log 2>&1; then
    echo "[dynamic] GATE PASSED $(date '+%T')"
    bash /mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/prof_capture.sh   # profiling: start→64条→stop→归档
  else
    echo "[dynamic] GATE FAILED (see verify_dynamic.log), profiling skipped"
    tail -3 $OUT/verify_dynamic.log
  fi
fi
grep -a "migrate done" $OUT/pd.log | tail -2

# ── ② off ──
echo "── [off] start $(date '+%T')"
bash /mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/pd8_group.sh off off 0

# ── ③ uniform ──
echo "── [uniform] start $(date '+%T')"
bash /mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/pd8_group.sh uniform dynamic_uniform 1

echo "===== overnight done $(date '+%F %T') ====="
