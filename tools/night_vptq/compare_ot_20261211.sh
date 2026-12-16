#!/bin/bash
# =============================================================================
# OverThinking 编辑前后对比评测(2026-12-12,一次性任务)
#   编辑前: bf16-absorbed-block32(serve_baseline 官方口径)
#   编辑后: vq2a8 edited a2/a3/a4/a5(20261211,run_w2a8 graph+32)
#   数据集: aime25 ×3 遍;口径与 alpha_sweep.sh 一致(thinking t=1 seed=0
#           concurrency=64 max_tokens=131072 离线包)
# 幂等:STATE 下 done_<tag>/fail_<tag> 断点;每组 等NPU→起服→sanity→评测→停服
# =============================================================================
set -u
W=/mnt/share/w00608002/work/VPTQ
VQ=$W/vllm-ascend-vq2a8
OUT=$W/output/overthinking_compare_20261211
STATE=$OUT/.state
EVAL_DATA=/mnt/share/w00608002/weight/vq2a8-eval-data
PORT=9000
mkdir -p "$STATE"
LOG=$OUT/compare.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# tag|model_dir|serve(baseline|vq2a8)
EVAL_GROUPS=(
  "pre|/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-bf16-absorbed-block32|baseline"
  "a2|/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-a2-20261211-113446|vq2a8"
  "a3|/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-a3-20261211-115021|vq2a8"
  "a4|/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-a4-20261211-120052|vq2a8"
  "a5|/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-a5-20261211-121316|vq2a8"
)

free_hbm() {
    npu-smi info 2>/dev/null | python3 -c "
import sys, re
hbm = re.findall(r'(\d+)\s*/\s*98304', sys.stdin.read())
print('free' if len(hbm) == 8 and all(int(x) < 10000 for x in hbm) else 'busy')"
}

wait_npu() {
    local stable=0
    while true; do
        if [ "$(free_hbm)" = "free" ]; then
            stable=$((stable+1)); [ $stable -ge 3 ] && return 0
        else stable=0; fi
        sleep 60
    done
}

stop_serve() {
    ps aux | grep -E "vllm serve|VLLM::|EngineCore|from multiprocessing" | grep -v grep \
        | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 15
    ps aux | grep -E "vllm serve|VLLM::|EngineCore|from multiprocessing" | grep -v grep \
        | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 5
}

serve_up() {   # $1=model $2=mode(baseline|vq2a8) $3=logfile
    if [ "$2" = baseline ]; then
        MODEL=$1 PORT=$PORT setsid nohup bash "$VQ/tools/night_vptq/serve_baseline.sh" \
            > "$3" 2>&1 &
    else
        MODEL=$1 PORT=$PORT MODE=graph MAX_SEQS=32 \
            setsid nohup bash "$VQ/run_w2a8_dp8_ep8.sh" > "$3" 2>&1 &
    fi
}

sanity() {
    curl -s -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"dsv","messages":[{"role":"user","content":"用一句话解释勾股定理并算 3-4-5 三角形斜边。"}],"max_tokens":512}' \
        | python3 -c "
import json,sys
try:
    d=json.load(sys.stdin); c=d['choices'][0]; t=c['message'].get('content') or ''
    print(1 if c['finish_reason']=='stop' and '5' in t and len(t)>30 else 0)
except Exception: print(0)"
}

run_eval() {   # $1=target $2=tag
    local runner=(bash tools/tests/run_vq2a8_evalscope_accuracy.sh)
    [ "$1" = baseline ] && runner=(python3 -u tools/tests/run_evalscope_accuracy.py baseline)
    ( cd "$VQ" && "${runner[@]}" \
        --model dsv --base-url "http://127.0.0.1:$PORT" \
        --datasets aime25 \
        --offline-data-dir "$EVAL_DATA" \
        --thinking --temperature 1 --top-p 1 --seed 0 --repeats 3 \
        --concurrency 64 --max-tokens 131072 --timeout 7200 \
        --label "otcmp-$2-aime25-r3" \
        --result-dir "$OUT/accuracy_$2" ) >> "$LOG" 2>&1
}

for g in "${EVAL_GROUPS[@]}"; do
    IFS='|' read -r tag model mode <<< "$g"
    [ -f "$STATE/done_$tag" ] && { log "$tag done(skip)"; continue; }
    [ -f "$STATE/fail_$tag" ] && { log "$tag fail(skip)"; continue; }

    wait_npu
    log "== $tag: 起服($mode,$model) =="
    stop_serve
    serve_up "$model" "$mode" "$STATE/serve_$tag.log"

    w=0 ok=0
    until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; do
        sleep 30; w=$((w+30))
        grep -qE "EngineCore failed|RuntimeError" "$STATE/serve_$tag.log" 2>/dev/null && break
        [ $w -gt 2700 ] && break
    done
    if curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; then
        ok=$(sanity)
    fi
    if [ "$ok" != "1" ]; then
        log "✗ $tag 起服/sanity 失败(见 $STATE/serve_$tag.log),跳过"
        stop_serve; touch "$STATE/fail_$tag"; continue
    fi
    log "✓ $tag 服务就绪 + sanity 通过(${w}s),开始 aime25 ×3 评测"

    run_eval "$mode" "$tag"
    rc=$?
    stop_serve
    if [ $rc -eq 0 ]; then
        touch "$STATE/done_$tag"; log "✓ $tag 完成 → $OUT/accuracy_$tag"
    else
        log "✗ $tag 评测 rc=$rc(中断,重跑本脚本可续)"
    fi
done

log "全组处理完毕,汇总:"
for g in "${EVAL_GROUPS[@]}"; do
    IFS='|' read -r tag _ _ <<< "$g"
    st=$([ -f "$STATE/done_$tag" ] && echo done || { [ -f "$STATE/fail_$tag" ] && echo FAIL || echo pending; })
    log "  $tag: $st"
done
n_done=$(ls "$STATE"/done_* 2>/dev/null | wc -l)
[ "$n_done" -eq ${#EVAL_GROUPS[@]} ] && touch "$STATE/all_done"
log "对比评测结束($n_done/${#EVAL_GROUPS[@]} 组完成)"
