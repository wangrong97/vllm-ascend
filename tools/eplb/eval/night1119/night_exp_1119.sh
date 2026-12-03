#!/usr/bin/env bash
# 夜间实验主编排(2026-11-19): evalscope 精度三组 E1→E2→E4 重跑
#   E1 = FP8×FP8 基线(target=baseline)
#   E2 = noperm×noperm W2A8(target=vq2a8)
#   E4 = attnD×repack 混搭(target=vq2a8, smoke 乱码门禁不过即熔断留样)
# 机制(继承 night1118/night3): 00:00+8卡 gate / 组级断点(.e*_done) / watchdog 90min /
#   停服60s HCCL缓冲 / E1 OOM 降档一次 / supervisor 重拉+熔断(.halt)
# 评测: run_evalscope_accuracy.py (gpqa+aime25, repeats=5, c64, thinking high, t=1)
# 标记: $OUT/.e1_done .e2_done .e4_done .finished .halt
set -uo pipefail

REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
W=/mnt/share/w00608002/weight
OUT=/mnt/share/w00608002/work/eplb/output/night_exp_20261119
MAIN_LOG=$OUT/main.log
MIDNIGHT=$(date -d '2026-11-20 00:00' +%s)
M_FP8=$W/DeepSeek-V4-Flash-0731
M_NOPERM=$W/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103
M_ATTND=$W/DeepSeek-V4-Flash-0731-32x32-noperm-w4a4c8-attnD
ESC_DATA=$W/vq2a8-eval-data

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$MAIN_LOG"; }
mkdir -p "$OUT"

# ---------- 服务生命周期(继承 night1118) ----------
stop_server() {
    local p
    for p in $(pgrep -f "run_pd_w2a8_eager_graph[.]sh"); do kill -TERM "$p" 2>/dev/null; done
    sleep 15
    for p in $(ps -eo pid,cmd | awk '/vllm[.]entrypoints|load_balance_proxy_server/ && !/awk/ {print $1}'); do kill -9 "$p" 2>/dev/null; done
    for p in $(npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | awk -F'|' 'NF>4 {gsub(/ /,"",$6); if ($6+0>1000) print $6}'); do
        kill -9 "$p" 2>/dev/null; done
    sleep 60   # HCCL/AICPU 设备回收缓冲
    # 48G/卡模型释放慢于 60s(2026-11-20 E2 轮 free 39G 实测): 轮询等 HBM 回落
    local deadline=$((SECONDS + 900)) busy
    while (( SECONDS < deadline )); do
        busy=$(npu-smi info 2>/dev/null | awk '/\/ 98304/{print $(NF-3)+0}' | awk '$0>10000' | wc -l)
        (( busy == 0 )) && break
        sleep 15
    done
    # Mooncake/HCCL/proxy 端口残留(2026-11-20 E2 轮 20003 in use): 等待释放
    local deadline2=$((SECONDS + 300)) ports_busy
    while (( SECONDS < deadline2 )); do
        ports_busy=$(ss -tan 2>/dev/null | awk '$4 ~ /:(2000[0-9]|2955[0-9]|8000)$/ && $1 != "TIME-WAIT"' | wc -l)
        (( ports_busy == 0 )) && break
        sleep 10
    done
    log "服务已停清场"
}
gate_cards() {  # 8 卡空闲(<10G)稳定 60s(deadline 2h)
    local deadline=$((SECONDS + 7200)) stable=0 free
    while :; do
        free=$(npu-smi info 2>/dev/null | awk '/\/ 98304/{print $(NF-3)+0}' | awk '$0<10000' | wc -l)
        if [[ "$free" == "8" ]]; then stable=$((stable+15)); (( stable >= 60 )) && return 0
        else
            (( stable > 0 )) && log "[gate] 卡被占(空闲 ${free}/8), 等待..."
            stable=0
        fi
        (( SECONDS < deadline )) || { log "[error] 等 8 卡空闲超时(2h), 本轮放弃"; return 1; }
        sleep 15
    done
}
start_server() {  # $1=MODEL_P $2=MODEL_D $3=serve日志  可选 KV_BYTES/MAX_LEN 降档
    local envs=(MODEL_P="$1" MODEL_D="$2" QUANT=auto)
    [[ -n "${KV_BYTES:-}" ]] && envs+=("KV_BYTES=$KV_BYTES")
    [[ -n "${MAX_LEN:-}" ]] && envs+=("MAX_LEN=$MAX_LEN")
    ( cd "$REPO" && env "${envs[@]}" setsid nohup bash tools/eplb/serve/run_pd_w2a8_eager_graph.sh \
        --with-proxy >> "$3" 2>&1 & )
    local deadline=$((SECONDS + 2400)) grace=$((SECONDS + 180))
    until curl -s -m 3 http://127.0.0.1:9001/v1/models >/dev/null 2>&1 && \
          curl -s -m 3 http://127.0.0.1:9002/v1/models >/dev/null 2>&1; do
        if ! pgrep -f "vllm[.]entrypoints" >/dev/null; then
            if (( SECONDS < grace )) && pgrep -f "run_pd_w2a8_eager_graph" >/dev/null; then sleep 10; continue; fi
            log "[error] serve 进程退出(见 $3 尾部)"; tail -5 "$3" | tee -a "$MAIN_LOG"; return 1
        fi
        (( SECONDS < deadline )) || { log "[error] serve 就绪超时(40min)"; return 1; }
        sleep 20
    done
    log "serve 就绪 ($1 × $2)"
}
smoke() {  # $1=标签: 3 试含 1081 通过
    local label=$1 resp text i
    for i in 1 2 3; do
        resp=$(curl -s -m 180 http://127.0.0.1:8000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{"model":"dsv","messages":[{"role":"user","content":"请先做一段自我介绍，然后计算 23×47，一步一步算，最后单独一行给出答案数字。"}],"max_tokens":4096,"temperature":0.6}' || true)
        text=$(python3 -c "
import json,sys
try:
    r=json.loads(sys.stdin.read()); m=r['choices'][0]['message']
    print((m.get('reasoning_content') or '')+(m.get('content') or ''))
except Exception: print('')" <<<"$resp" 2>/dev/null)
        [[ "$text" == *1081* ]] && { log "[smoke:$label] ✅ 通过(len=${#text})"; return 0; }
        log "[smoke:$label] 第${i}次未含1081(len=${#text}): $(echo "$text" | head -c 120)"
        sleep 20
    done
    return 1
}

# ---------- evalscope 评测(整组一次, 无 dataset 级断点; rc=0 即完整出分) ----------
run_esc() {  # $1=target(baseline|vq2a8) $2=label $3=result_dir
    mkdir -p "$3"
    # 断点续跑: $OUT/evalscope/.resume_<阶段名> 存在(内含上次崩溃 run 目录)则 --use-cache
    local RESUME_FLAG=()
    local RMARK="$OUT/evalscope/.resume_$(basename "$3")"
    if [[ -f "$RMARK" ]]; then
        RESUME_FLAG=(--use-cache "$(cat "$RMARK")")
        log "evalscope 续跑: $(basename "$3") 复用 $(cat "$RMARK") 的缓存预测"
    fi
    ( cd "$REPO" && python3 -u tools/tests/run_evalscope_accuracy.py "$1" \
        --base-url http://127.0.0.1:8000 --model dsv \
        --datasets gpqa aime25 --offline-data-dir "$ESC_DATA" \
        --thinking --reasoning-effort high \
        --temperature 1 --top-p 1 --seed 0 --repeats 5 \
        --concurrency 256 --max-tokens 131072 --timeout 7200 \
        --label "$2" --result-dir "$3" "${RESUME_FLAG[@]}" >> "$MAIN_LOG" 2>&1 )
    local rc=$?
    log "evalscope[$1 $2] rc=$rc"
    # 崩溃自动落续跑标记: 下轮 --use-cache 从最新 run 的预测缓存接力(2026-11-24 补, 原先需人工写)
    if (( rc != 0 )); then
        local latest
        latest=$(ls -dt "$3"/2026* 2>/dev/null | head -1)
        if [[ -n "$latest" && -d "$latest/predictions/dsv" ]]; then
            echo "$latest" > "$RMARK"
            log "续跑标记已自动更新 → $latest"
        fi
    fi
    return $rc
}

# ---------- watchdog: 90min 无进展杀卡死 evalscope / 重置服务(30min 一检) ----------
(
    while sleep 1800; do
        [[ -f "$OUT/.finished" || -f "$OUT/.halt" ]] && exit 0
        [[ -n $(find "$OUT" -newermt '90 minutes ago' -print -quit 2>/dev/null) ]] && continue
        [[ -n $(find "$MAIN_LOG" -newermt '90 minutes ago' 2>/dev/null) ]] && continue
        if pgrep -f "run_evalscope_accuracy" >/dev/null 2>&1; then
            echo "[$(date '+%m-%d %H:%M:%S')] [watchdog] 90min 无进展, 杀卡死 evalscope" >> "$MAIN_LOG"
            pkill -9 -f "run_evalscope_accuracy"
        elif pgrep -f "vllm[.]entrypoints" >/dev/null 2>&1; then
            echo "[$(date '+%m-%d %H:%M:%S')] [watchdog] 90min 无进展, 重置服务" >> "$MAIN_LOG"
            pkill -9 -f "vllm[.]entrypoints"; pkill -9 -f "run_pd_w2a8_eager_graph"
        fi
    done
) &
WATCHDOG_PID=$!
trap 'kill $WATCHDOG_PID 2>/dev/null' EXIT

# ---------- 阶段引擎 ----------
run_stage() {  # $1=阶段名 $2=MODEL_P $3=MODEL_D $4=done标记 $5=严格smoke(1=E4) $6=target $7=label
    local st=$1 MP=$2 MD=$3 DONE=$4 STRICT=$5 TGT=$6 LABEL=$7
    local SL="$OUT/serve_${st}.log"
    [[ -f "$OUT/$DONE" ]] && { log "$st 已 done, 秒过"; return 0; }
    log "$st: gate(00:00 + 8卡)"
    while (( $(date +%s) < MIDNIGHT )); do sleep 60; done
    gate_cards || return 1
    stop_server
    # KV=8G: op2 模型 48G/卡 + JIT 峰值下 24G 会 OOM(2026-11-20 实测); 8G 验证通过
    # len 保持 135000(默认): max-tokens 131072 需要 len>131072+prompt; 降档只降 KV 不压 len
    if ! KV_BYTES=8589934592 start_server "$MP" "$MD" "$SL"; then
        log "$st 首次起服失败 → 降档重试(KV=4G)"
        stop_server
        KV_BYTES=4294967296 start_server "$MP" "$MD" "$SL" || { log "[error] $st 起服失败, 本轮放弃"; return 1; }
    fi
    if ! smoke "$st"; then
        if [[ "$STRICT" == "1" ]]; then
            log "[halt] $st smoke 未过(混搭乱码?) → 留样熔断, 人工分析后 rm $OUT/.halt 续跑"
            curl -s -m 60 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
                -d '{"model":"dsv","messages":[{"role":"user","content":"你好，请自我介绍"}],"max_tokens":512,"temperature":0.6}' \
                > "$OUT/${st}_smoke_garbled_sample.json" 2>/dev/null
            stop_server; touch "$OUT/.halt"; return 1
        fi
        log "[warn] $st smoke 1081 未过但继续(非门禁组)"
    fi
    run_esc "$TGT" "$LABEL" "$OUT/evalscope/${st}" || { stop_server; return 1; }
    stop_server
    touch "$OUT/$DONE"; log "$st ✅ 完成"
}

run_stage E1_fp8  "$M_FP8"    "$M_FP8"    .e1_done 0 baseline "fp8-pd-t1-r5-c64"      || true
run_stage E2_w2a8 "$M_NOPERM" "$M_NOPERM" .e2_done 0 vq2a8    "w2a8-noperm-pd-t1-r5-c64" || true
run_stage E4_mixed "$M_ATTND" "$M_NOPERM" .e4_done 1 vq2a8    "mixed-attnD-w2a8noperm-pd-t1-r5-c64" || true

# ---- 链尾 ----
ALLDONE=1
[[ -f "$OUT/.e1_done" ]] || ALLDONE=0
[[ -f "$OUT/.e2_done" ]] || ALLDONE=0
[[ -f "$OUT/.e4_done" ]] || ALLDONE=0
if (( ALLDONE )); then
    touch "$OUT/.finished"; log "夜间链全部结束 ✅"
else
    log "仍有阶段未完成 → 本轮退出, supervisor 将重拉补跑"
    exit 1
fi
