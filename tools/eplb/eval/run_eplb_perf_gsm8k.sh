#!/usr/bin/env bash
# EPLB 性能采集(PD 分离 DP4×EP4, v2 基于已验证的 v6 PD 启动器)
# 三组: off(基线) vs dynamic(混精感知) vs dynamic_uniform(标准)
# 服务: tools/eplb/serve/run_pd_w2a8_eager_graph.sh(已含proxy修复/warmup跳过/Ninja对齐)
# 压测: ais_bench perf, gsm8k 300条, batch 8, model=dsv @ proxy:8000
# 外部可配: EPLB_PERF_GROUPS(组列表, 默认 "off dynamic uniform")
#           EPLB_PERF_OUT(产物根目录) · EPLB_PERF_PROF=1(开 profiling, 默认关——
#             开启时数字含采集开销, 勿用于严格性能对比; trace 落每组 profiling/{P,D})
# 产物: /mnt/share/w00608002/work/eplb/output/eplb_perf_<ts>/{off,dynamic,uniform}/
#   每组: pd.log(P/D serve 全量 stdout,含 [mp-eplb] cycle 负载观测) + press.log
#         + npu.csv + aisbench/ + proxy.log(该组 proxy 快照) + mp_eplb_cycles.log
#         (从 pd.log 提取的逐 cycle 负载行) + mp_eplb_load_summary.txt(热点比/
#         moves/rank 不均衡汇总, mp_cycle_summary.py 生成)
#         + profiling/{P,D}(仅 EPLB_PERF_PROF=1: torch profiler trace)
set -uo pipefail
REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
SERVE="$REPO/tools/eplb/serve/run_pd_w2a8_eager_graph.sh"
MODEL=/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103
OUT="${EPLB_PERF_OUT:-/mnt/share/w00608002/work/eplb/output/eplb_perf_$(date +%m%d_%H%M)}"
mkdir -p "$OUT"; echo "$OUT" > /tmp/eplb_perf_dir
OPTS='{"K":8,"R_vq2":16,"R_mx4":8,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'
PD_PID=""; PROXY_PID=""

clean_npu() { for round in 1 2 3; do local k=0
    for p in $(npu-smi info 2>/dev/null | awk '/Process id/{f=1;next} f&&/^\| [0-9]/{print $3}'); do
      [[ "$(readlink /proc/$p/exe 2>/dev/null)" == *python* ]] && { kill -9 "$p" 2>/dev/null; k=$((k+1)); }; done
    sleep 5; (( k == 0 )) && break; done; }

stop_pd() {
  [[ -n "$PD_PID" ]] && kill "$PD_PID" 2>/dev/null
  sleep 10
  for p in $(ps -eo pid,cmd | awk '/[v]llm.entrypoints|[r]un_pd_w2a8|[p]roxy_server_exam/ {print $1}'); do kill -9 "$p" 2>/dev/null; done
  sleep 5
  clean_npu
  PD_PID=""
}

run_group() {  # $1=tag $2=eplb模式
  local tag=$1 mode=$2
  echo "===== [$tag] D侧eplb=$mode $(date '+%F %T') =====" | tee -a "$OUT/summary.txt"
  clean_npu; sleep 10; mkdir -p "$OUT/$tag"

  # profiling 目录(EPLB_PERF_PROF=1 时启用; 空串=serve 侧不注入, 零开销)
  local PD_P="" PD_D=""
  if [[ "${EPLB_PERF_PROF:-0}" == "1" ]]; then
    PD_P="$OUT/$tag/profiling/P"; PD_D="$OUT/$tag/profiling/D"
    mkdir -p "$PD_P" "$PD_D"
    echo "[$tag] profiling 开启(trace→$OUT/$tag/profiling/)——数字含采集开销,勿用于严格对比" | tee -a "$OUT/summary.txt"
  fi

  # 起 PD (v6 启动器, noperm 权重, EPLB_MODE 注入 D 侧)
  EPLB_MODE="$mode" EPLB_OPTIONS="$OPTS" \
  MODEL_P="$MODEL" MODEL_D="$MODEL" \
  PROF_DIR_P="$PD_P" PROF_DIR_D="$PD_D" \
    nohup bash "$SERVE" --with-proxy > "$OUT/$tag/pd.log" 2>&1 &
  PD_PID=$!

  # 等就绪(P+D+proxy)
  local dl=0 P=0 D=0 PR=0
  while (( dl < 90 )); do
    P=$(curl -s --max-time 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    D=$(curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    PR=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
    [[ "$P$D$PR" == "111" ]] && break
    grep -qm1 'one instance exited' "$OUT/$tag/pd.log" 2>/dev/null && { echo "[$tag] PD退出: $(tail -3 "$OUT/$tag/pd.log" | tr '\n' ' ' | cut -c1-120)" | tee -a "$OUT/summary.txt"; stop_pd; return 1; }
    sleep 10; dl=$((dl+1)); done
  [[ "$P$D$PR" == "111" ]] || { echo "[$tag] 就绪超时" | tee -a "$OUT/summary.txt"; stop_pd; return 1; }
  echo "[$tag] PD+proxy就绪($(date '+%H:%M:%S'))" | tee -a "$OUT/summary.txt"

  # smoke(1081)
  local SM=$(curl -s --max-time 120 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"dsv","messages":[{"role":"user","content":"计算 23 * 47 等于多少"}],"max_tokens":1024,"temperature":0}' | grep -c 1081)
  [[ "$SM" != "1" ]] && { echo "[$tag] smoke失败(无1081)" | tee -a "$OUT/summary.txt"; stop_pd; return 1; }
  echo "[$tag] smoke✅(含1081)" | tee -a "$OUT/summary.txt"

  # NPU 采样
  python "$REPO/tools/eplb/collect/eplb_tools/npu_load_sampler.py" --output "$OUT/$tag/npu.csv" --interval 2 --duration 0 &
  local NP=$!

  # profiling 窗口开启: 压测前启动(11-09 教训——中途补启触发 CANN registerClient
  # 线程错误; profile API 在 P/D 各自主端口, serve 已带 --profiler-config)
  if [[ -n "$PD_P" ]]; then
    curl -s --max-time 120 -X POST http://127.0.0.1:9001/start_profile \
      && curl -s --max-time 120 -X POST http://127.0.0.1:9002/start_profile \
      && echo "[$tag] profiling 已启动(P:9001+D:9002,压测窗口内)" | tee -a "$OUT/summary.txt" \
      || echo "[$tag] !! profiling 启动失败(start_profile 返回非零)" | tee -a "$OUT/summary.txt"
  fi

  # ais_bench perf
  local T0=$(ls -t /mnt/share/w00608002/work/benchmark/outputs/default/ 2>/dev/null | head -1)
  (cd /mnt/share/w00608002/work/benchmark && ais_bench --models vllm_api_stream_chat \
    --datasets gsm8k_gen_0_shot_cot_str_perf --debug --summarizer default_perf --mode perf \
    --num-prompts 300) >> "$OUT/$tag/press.log" 2>&1 &
  local APID=$!

  # 停滞检测: 每2分钟 FIN 零增量×6 → 中止
  local last=-1 zero=0 fin
  while kill -0 $APID 2>/dev/null; do
    sleep 120
    fin=$(tail -1 "$OUT/$tag/press.log" 2>/dev/null | tr '\r' '\n' | tail -1 | grep -oE 'FIN=[0-9]+' | grep -oE '[0-9]+$'); fin=${fin:-0}
    if [[ "$fin" == "$last" ]]; then zero=$((zero+1)); else zero=0; fi; last=$fin
    echo "[$tag] 巡检 FIN=$fin zero=$zero" >> "$OUT/summary.txt"
    (( zero >= 6 )) && { echo "[$tag] !! 停滞12min判hang,中止" | tee -a "$OUT/summary.txt"
      kill -9 $APID 2>/dev/null; pkill -9 -f 'ais_bench.*gsm8k' 2>/dev/null; break; }
  done
  wait $APID 2>/dev/null; local RC=$?
  kill $NP 2>/dev/null

  # profiling 窗口关闭 + trace 落盘等待(文件数连续两轮稳定或超时 120s 即收)
  if [[ -n "$PD_P" ]]; then
    curl -s --max-time 300 -X POST http://127.0.0.1:9001/stop_profile 2>/dev/null || true
    curl -s --max-time 300 -X POST http://127.0.0.1:9002/stop_profile 2>/dev/null || true
    echo "[$tag] profiling 已停止,等待 trace 落盘..." | tee -a "$OUT/summary.txt"
    local PN=-1 PC=0
    for ((i=0; i<24; i++)); do
      PC=$(find "$PD_P" "$PD_D" -type f 2>/dev/null | wc -l)
      [[ "$PC" == "$PN" && "$PC" -gt 0 ]] && break
      PN=$PC; sleep 5
    done
  fi

  # 归档
  local T1 tries=0
  while (( tries < 60 )); do T1=$(ls -t /mnt/share/w00608002/work/benchmark/outputs/default/ | head -1)
    [[ "$T1" != "$T0" ]] && break; sleep 5; tries=$((tries+1)); done
  [[ "$T1" != "$T0" ]] && cp -a "/mnt/share/w00608002/work/benchmark/outputs/default/$T1" "$OUT/$tag/aisbench" 2>/dev/null
  echo "[$tag] 完成 rc=$RC aisbench:$T1 $(date '+%H:%M:%S')" | tee -a "$OUT/summary.txt"

  # ---- 日志落档(§11 #12): proxy 快照 + mp-eplb cycle 负载观测提取与汇总 ----
  cp -a "$REPO/proxy_8000.log" "$OUT/$tag/proxy.log" 2>/dev/null || true
  grep -a "\[mp-eplb\]" "$OUT/$tag/pd.log" > "$OUT/$tag/mp_eplb_cycles.log" 2>/dev/null || true
  local NC=0; [[ -s "$OUT/$tag/mp_eplb_cycles.log" ]] && NC=$(wc -l < "$OUT/$tag/mp_eplb_cycles.log")
  if [[ "$mode" != "off" && "$NC" -eq 0 ]]; then
    echo "[$tag] !! pd.log 无 [mp-eplb] cycle 记录(mode=$mode)——负载观测缺失,driver 可能未生效" | tee -a "$OUT/summary.txt"
  fi
  python "$REPO/tools/eplb/collect/eplb_tools/mp_cycle_summary.py" \
    --input "$OUT/$tag/mp_eplb_cycles.log" --output "$OUT/$tag/mp_eplb_load_summary.txt" 2>/dev/null \
    && sed -n '1,8p' "$OUT/$tag/mp_eplb_load_summary.txt" | tee -a "$OUT/summary.txt" || true
  echo "[$tag] 日志落档: pd.log=$(du -h "$OUT/$tag/pd.log" 2>/dev/null | cut -f1) cycles=$NC proxy=$(wc -l < "$OUT/$tag/proxy.log" 2>/dev/null || echo 0)行" | tee -a "$OUT/summary.txt"
  if [[ -n "$PD_P" ]]; then
    local TP=$(find "$PD_P" -type f 2>/dev/null | wc -l) TD=$(find "$PD_D" -type f 2>/dev/null | wc -l)
    if (( TP + TD == 0 )); then
      echo "[$tag] !! profiling 开启但 trace 为 0(P=$TP D=$TD)——检查 serve 日志中 profiler 报错" | tee -a "$OUT/summary.txt"
    else
      echo "[$tag] profiling 落档: P=$TP 文件 D=$TD 文件" | tee -a "$OUT/summary.txt"
    fi
  fi

  stop_pd
  return 0
}

# 组列表可由环境变量指定(autopilot 增量重跑失败组); 默认三组全跑
GROUPS_RUN="${EPLB_PERF_GROUPS:-off dynamic uniform}"
for g in $GROUPS_RUN; do
  case "$g" in
    off)     run_group off off ;;
    dynamic) run_group dynamic dynamic ;;
    uniform) run_group uniform dynamic_uniform ;;
    *) echo "[skip] 未知组: $g" | tee -a "$OUT/summary.txt" ;;
  esac
done
echo "===== 全部完成 $(date '+%F %T') =====" | tee -a "$OUT/summary.txt"
for tag in $GROUPS_RUN; do
  echo "----- [$tag] perf 摘要 -----"
  find "$OUT/$tag/aisbench/summary" -name '*.md' 2>/dev/null | head -1 | xargs cat 2>/dev/null | head -25
done
