#!/usr/bin/env bash
# 对话正确性确认后的 profiling 采集窗口: start → aisbench 负载 → stop → 归档
set -uo pipefail
OUT=/mnt/share/w00608002/work/eplb/output/eplb_pd8_eplb_1125
echo "[prof] start_profile $(date '+%T')"
curl -s --max-time 120 -X POST http://127.0.0.1:9001/start_profile >/dev/null && echo "P on"
curl -s --max-time 120 -X POST http://127.0.0.1:9002/start_profile >/dev/null && echo "D on"
cd /mnt/share/w00608002/work/benchmark
timeout 480 ais_bench --models vllm_api_stream_chat --datasets gsm8k_gen_0_shot_cot_str_perf \
  --debug --summarizer default_perf --mode perf --num-prompts 64 > $OUT/press_prof.log 2>&1
echo "[prof] load rc=$? $(date '+%T')"
curl -s --max-time 300 -X POST http://127.0.0.1:9001/stop_profile >/dev/null && echo "P off"
curl -s --max-time 300 -X POST http://127.0.0.1:9002/stop_profile >/dev/null && echo "D off"
for i in $(seq 1 12); do
  TP=$(find $OUT/profiling/P -type f 2>/dev/null | wc -l); TD=$(find $OUT/profiling/D -type f 2>/dev/null | wc -l)
  echo "[prof] traces P=$TP D=$TD"
  (( TP + TD > 4 )) && sleep 10 || break
done
# 归档: cycle 负载观测提取 + 汇总
cd /mnt/share/w00608002/work/eplb/vllm-ascend
grep -a "\[mp-eplb\]" $OUT/pd.log > $OUT/mp_eplb_cycles.log 2>/dev/null || true
python3 tools/eplb/collect/eplb_tools/mp_cycle_summary.py \
  --input $OUT/mp_eplb_cycles.log --output $OUT/mp_eplb_load_summary.txt 2>/dev/null || true
echo "[prof] archived: $(du -sh $OUT/profiling 2>/dev/null | cut -f1) traces, cycles=$(wc -l < $OUT/mp_eplb_cycles.log 2>/dev/null)"
