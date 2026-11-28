#!/usr/bin/env bash
# 单组采集: pd8_group.sh <tag> <eplb_mode> <migrate 0|1>
#   off            → 无 EPLB(基线)
#   dynamic        → 混精 eplb(优化后唯一实现: ring 累计+融合算子+真实搬运;
#                    plan-only 与 FLUSH/FUSED 开关已删除, 2026-11-28)
# 外部可配: OUT_ROOT(输出根, 默认 eplb_pd8_eplb_1125) · EPLB_OPTIONS(默认
#            swap-only R=0; 冗余副本组用 R_vq2/R_mx4>0 覆盖) · MODEL
set -uo pipefail
TAG=$1; MODE=$2; MIG=$3
OUT_ROOT=${OUT_ROOT:-/mnt/share/w00608002/work/eplb/output/eplb_pd8_eplb_1125}
OUT=$OUT_ROOT/$TAG
REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
MODEL=${MODEL:-/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103}
EPLB_OPTIONS=${EPLB_OPTIONS:-'{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'}
mkdir -p $OUT/profiling/{P,D}

# 清场
for p in $(ps -eo pid,cmd | awk '/[r]un_pd_w2a8|[l]oad_balance_proxy|[v]llm.entrypoints/ {print $1}'); do kill -9 "$p" 2>/dev/null; done; sleep 3
for p in $(ls /proc | grep -E '^[0-9]+$'); do ls -l /proc/$p/fd 2>/dev/null | grep -q davinci && kill -9 "$p" 2>/dev/null; done; sleep 10

# 起服(dynamic = 规划+真实搬运, EPLB_MIGRATE/UNSAFE 已是 no-op 仅为兼容保留)
ENVS=(MODEL_P=$MODEL MODEL_D=$MODEL EPLB_MODE=$MODE
      PROF_DIR_P=$OUT/profiling/P PROF_DIR_D=$OUT/profiling/D)
if [[ "$MIG" == "1" && "$MODE" != "off" ]]; then
  ENVS+=(EPLB_MIGRATE=1 EPLB_MIGRATE_UNSAFE=1 EPLB_OPTIONS="$EPLB_OPTIONS")
fi
cd $REPO
env "${ENVS[@]}" nohup bash tools/eplb/serve/run_pd_w2a8_eager_graph.sh --with-proxy > $OUT/pd.log 2>&1 &
echo "[$TAG] serve pid=$!"

# 就绪
for i in $(seq 1 30); do
  P=$(curl -s --max-time 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
  D=$(curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
  PR=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
  [[ "$P$D$PR" == "111" ]] && { echo "[$TAG] READY after ${i}x20s"; break; }
  grep -qm1 'one instance exited' $OUT/pd.log && { echo "[$TAG] EXITED"; exit 1; }
  sleep 20
done
[[ "$P$D$PR" == "111" ]] || { echo "[$TAG] ready timeout"; exit 1; }

# 对话正确性(1 轮快检;off 应全对, uniform 需全对)
python3 /mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/collect/verify_conv.py 1 | tee $OUT/verify.log

# profiling 采集(SKIP_PROF=1 跳过, 只跑功能/迁移验证)
if [[ "${SKIP_PROF:-0}" != "1" ]]; then
curl -s --max-time 120 -X POST http://127.0.0.1:9001/start_profile >/dev/null && echo "[$TAG] P-prof on"
curl -s --max-time 120 -X POST http://127.0.0.1:9002/start_profile >/dev/null && echo "[$TAG] D-prof on"
fi
cd /mnt/share/w00608002/work/benchmark
timeout 480 ais_bench --models vllm_api_stream_chat --datasets gsm8k_gen_0_shot_cot_str_perf \
  --debug --summarizer default_perf --mode perf --num-prompts 64 > $OUT/press_prof.log 2>&1
echo "[$TAG] load rc=$?"
if [[ "${SKIP_PROF:-0}" != "1" ]]; then
curl -s --max-time 300 -X POST http://127.0.0.1:9001/stop_profile >/dev/null && echo "[$TAG] P-prof off"
curl -s --max-time 300 -X POST http://127.0.0.1:9002/stop_profile >/dev/null && echo "[$TAG] D-prof off"
fi
for i in $(seq 1 12); do
  TP=$(find $OUT/profiling/P -type f 2>/dev/null | wc -l); TD=$(find $OUT/profiling/D -type f 2>/dev/null | wc -l)
  echo "[$TAG] traces P=$TP D=$TD"; (( TP + TD > 4 )) && sleep 10 || break
done

# 归档
cd $REPO
grep -a "\[mp-eplb\]" $OUT/pd.log > $OUT/mp_eplb_cycles.log 2>/dev/null || true
python3 tools/eplb/collect/eplb_tools/mp_cycle_summary.py \
  --input $OUT/mp_eplb_cycles.log --output $OUT/mp_eplb_load_summary.txt 2>/dev/null || true
echo "[$TAG] done: traces=$(find $OUT/profiling -type f | wc -l) cycles=$(wc -l < $OUT/mp_eplb_cycles.log 2>/dev/null || echo 0)"

# 停服清场
for p in $(ps -eo pid,cmd | awk '/[r]un_pd_w2a8|[l]oad_balance_proxy|[v]llm.entrypoints/ {print $1}'); do kill -9 "$p" 2>/dev/null; done; sleep 3
for p in $(ls /proc | grep -E '^[0-9]+$'); do ls -l /proc/$p/fd 2>/dev/null | grep -q davinci && kill -9 "$p" 2>/dev/null; done
sleep 10; echo "[$TAG] cleaned"
