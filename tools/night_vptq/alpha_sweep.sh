#!/bin/bash
# α 剂量扫描夜间评测(2026-12-10 04:00 启动):
#   4 个编辑权重(a2/a3/a4/a5)× (gpqa 198 + aime 30) × 3 遍,graph+32。
#   每组:等 NPU → 起服 → sanity → 评测 → 停服;幂等断点(done_<tag>)。
#   sanity 失败的组记警告跳过(α 过高的乱码防护),不中断扫描。
# 产物:output/night_vptq/20261202/accuracy_edited_<tag>/
set -u
W=/mnt/share/w00608002/work/VPTQ
VQ=$W/vllm-ascend-vq2a8
RUN=$W/output/night_vptq/20261202
STATE=$RUN/.alpha_sweep
EVAL_DATA=/mnt/share/w00608002/weight/vq2a8-eval-data
PORT=9000
mkdir -p "$STATE"
LOG=$RUN/alpha_sweep.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

MODELS=(
  /mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-a2-20261209-115626
  /mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-a3-20261209-144638
  /mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-a4-20261209-150943
  /mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-a5-20261209-153005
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
    ps aux | grep -E "vllm|VLLM" | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 15
    ps aux | grep -E "vllm|VLLM" | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 5
}

for M in "${MODELS[@]}"; do
    tag=$(basename "$M" | sed 's/.*-edited-\(a[0-9]*\).*/\1/')
    [ -f "$STATE/done_$tag" ] && { log "$tag done(skip)"; continue; }
    [ -f "$STATE/fail_$tag" ] && { log "$tag fail(skip)"; continue; }

    wait_npu
    log "== $tag:起服(α=$(cat "$M/EDIT_ALPHA.txt" 2>/dev/null | awk '{print $3}')) =="
    MODEL=$M PORT=$PORT MODE=graph MAX_SEQS=32 \
        setsid nohup bash "$VQ/run_w2a8_dp8_ep8.sh" \
        > "$STATE/serve_$tag.log" 2>&1 &

    w=0 ok=0
    until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; do
        sleep 15; w=$((w+15))
        grep -qE "RuntimeError|Executor failed" "$STATE/serve_$tag.log" 2>/dev/null && break
        [ $w -gt 900 ] && break
    done
    if curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; then
        ok=$(curl -s -m 120 "http://127.0.0.1:$PORT/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d '{"model":"dsv","messages":[{"role":"user","content":"用一句话解释勾股定理并算 3-4-5 三角形斜边。"}],"max_tokens":512}' \
            | python3 -c "
import json,sys
try:
    d=json.load(sys.stdin); c=d['choices'][0]; t=c['message'].get('content') or ''
    print(1 if c['finish_reason']=='stop' and '5' in t and len(t)>30 else 0)
except Exception: print(0)")
    fi
    if [ "$ok" != "1" ]; then
        log "✗ $tag 起服/sanity 失败(见 $STATE/serve_$tag.log),跳过"
        stop_serve; touch "$STATE/fail_$tag"; continue
    fi
    log "✓ $tag 服务就绪 + sanity 通过(${w}s)"

    log "$tag 评测(gpqa+aime ×3)"
    ( cd "$VQ" && bash tools/tests/run_vq2a8_evalscope_accuracy.sh \
        --model dsv --base-url "http://127.0.0.1:$PORT" \
        --datasets gpqa aime25 \
        --offline-data-dir "$EVAL_DATA" \
        --thinking --temperature 1 --top-p 1 --seed 0 --repeats 3 \
        --concurrency 64 --max-tokens 131072 --timeout 7200 \
        --label "alpha-$tag-r3" \
        --result-dir "$RUN/accuracy_edited_$tag" ) >> "$LOG" 2>&1
    rc=$?
    stop_serve
    if [ $rc -eq 0 ]; then
        touch "$STATE/done_$tag"; log "✓ $tag 完成 → accuracy_edited_$tag"
    else
        log "✗ $tag 评测 rc=$rc(killer/中断,下一轮 sweep 重试该组)"
    fi
done

# ---- 汇总 ----
log "全组处理完毕,汇总:"
for M in "${MODELS[@]}"; do
    tag=$(basename "$M" | sed 's/.*-edited-\(a[0-9]*\).*/\1/')
    st=$([ -f "$STATE/done_$tag" ] && echo done || { [ -f "$STATE/fail_$tag" ] && echo FAIL || echo pending; })
    log "  $tag: $st"
done
# 全部 done 才收链(供 supervisor 判断)
n_done=$(ls "$STATE"/done_* 2>/dev/null | wc -l)
[ "$n_done" -eq ${#MODELS[@]} ] && touch "$STATE/all_done"
log "α 扫描结束($n_done/${#MODELS[@]} 组完成)"
