#!/usr/bin/env bash
# D 节点 batch 梯度压测: off vs dynamic × MAX_SEQS 梯度, GSM8K 全量(不限 300 条)
# 用法: sweep_d_batch.sh "16 32 64 96" [prompts]
set -uo pipefail
BATCHES=${1:-"16 32 64"}
PROMPTS=${2:-2000}
OUT=/mnt/share/w00608002/work/eplb/output/eplb_dbatch_sweep_1127
REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
MODEL=/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103
mkdir -p $OUT

clean_all() {
  for p in $(ps -eo pid,cmd | awk '/[r]un_pd_w2a8|[l]oad_balance_proxy|[v]llm.entrypoints/ {print $1}'); do kill -9 "$p" 2>/dev/null; done; sleep 3
  for p in $(ls /proc | grep -E '^[0-9]+$'); do ls -l /proc/$p/fd 2>/dev/null | grep -q davinci && kill -9 "$p" 2>/dev/null; done
  for port in 29550 29551 9001 9002 20001 20002 20003; do pid=$(ss -tlnp 2>/dev/null | grep ":$port " | grep -oE "pid=[0-9]+" | head -1 | cut -d= -f2); [[ -n "$pid" ]] && kill -9 "$pid" 2>/dev/null; done
  # 等 HBM 回基线(死服后驱动 GC 需要时间, 不等则下组起服 HCCL 超时连环死)
  for i in $(seq 1 60); do
    local ok=0
    for mem in $(npu-smi info 2>/dev/null | sed -n '/Ascend950DT/{n;p}' | grep -oE "^ *[0-9]+ */ *98304" | tr -d ' ' | cut -d/ -f1); do
      (( mem <= 6000 )) && ok=$((ok+1))
    done
    (( ok >= 8 )) && { echo "[clean] HBM baseline after ${i}0s"; return 0; }
    sleep 10
  done
  echo "[clean] WARN: HBM not at baseline after 600s"
}

for BS in $BATCHES; do
  for MODE in off dynamic; do
    TAG="${MODE}_b${BS}"
    LOG=$OUT/${TAG}
    mkdir -p $LOG
    echo "===== [$TAG] start $(date '+%T') =====" | tee -a $OUT/sweep.log
    clean_all
    ENVS=(MODEL_P=$MODEL MODEL_D=$MODEL MAX_SEQS=$BS)
    [[ "$MODE" == "dynamic" ]] && ENVS+=(EPLB_MODE=dynamic EPLB_MIGRATE=1 EPLB_MIGRATE_UNSAFE=1 \
      EPLB_OPTIONS='{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}')
    cd $REPO
    env "${ENVS[@]}" setsid nohup bash tools/eplb/serve/run_pd_w2a8_eager_graph.sh --with-proxy > $LOG/pd.log 2>&1 < /dev/null &
    sleep 30
    # 就绪
    ok=0
    for i in $(seq 1 30); do
      P=$(curl -s --max-time 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
      D=$(curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
      PR=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && echo 1 || echo 0)
      [[ "$P$D$PR" == "111" ]] && { ok=1; echo "[$TAG] READY ${i}x20s" | tee -a $OUT/sweep.log; break; }
      grep -qm1 'one instance exited' $LOG/pd.log && break
      sleep 20
    done
    if [[ "$ok" != "1" ]]; then
      echo "[$TAG] SERVE-FAILED" | tee -a $OUT/sweep.log
      grep -aoE "(ValueError|RuntimeError)[: ].{0,80}" $LOG/pd.log | sort -u | head -2 | tee -a $OUT/sweep.log
      continue
    fi
    # 压测: 全量 GSM8K(数据集自带 ~1319 条, 不设 --num-prompts 上限)
    cd /mnt/share/w00608002/work/benchmark
    # 并发跟随档位: ais_bench 的并发=model 配置的 batch_size(--batch-size),
    # 不抬并发时 MAX_SEQS 只是空容量, batch 梯度测不出差异(-n 对该 task 无效)
    timeout 3600 ais_bench --models vllm_api_stream_chat --datasets gsm8k_gen_0_shot_cot_str_perf \
      --debug --summarizer default_perf --mode perf --batch-size $BS > $LOG/press.log 2>&1
    RC=$?
    # 归档
    T1=$(ls -t /mnt/share/w00608002/work/benchmark/outputs/default/ | head -1)
    [[ -n "$T1" ]] && cp -a "/mnt/share/w00608002/work/benchmark/outputs/default/$T1" $LOG/aisbench 2>/dev/null
    grep -aE "Benchmark Duration|Request Throughput|Total Token Throughput|Output Token|TPOT|Failed Requests" $LOG/press.log | grep -aE "total" | head -6 > $LOG/metrics.txt
    curl -s --max-time 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1 && ALIVE=alive || ALIVE=DEAD
    MIG=$(grep -ac "migrate: layer.*applied=1" $LOG/pd.log)
    echo "[$TAG] rc=$RC $ALIVE mig_units=$MIG done $(date '+%T')" | tee -a $OUT/sweep.log
    cat $LOG/metrics.txt | tee -a $OUT/sweep.log
    [[ "$MODE" == "dynamic" ]] && grep -a "\[mp-eplb\]" $LOG/pd.log > $LOG/mp_eplb_cycles.log 2>/dev/null
  done
done
echo "===== sweep done $(date '+%T') =====" | tee -a $OUT/sweep.log
clean_all
