#!/bin/bash
# OverThinking 对比:a6(α=6,2026-12-12 CPU 生成)评测
# 前置:a6 权重生成完成(/tmp/a6_edit.exit EXIT=0)+ 主链(a2~a5)跑完腾出 NPU
set -u
W=/mnt/share/w00608002/work/VPTQ
VQ=$W/vllm-ascend-vq2a8
OUT=$W/output/overthinking_compare_20261211
STATE=$OUT/.state
EVAL_DATA=/mnt/share/w00608002/weight/vq2a8-eval-data
PORT=9000
LOG=$OUT/compare.log
mkdir -p "$STATE"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

tag=a6
[ -f "$STATE/done_$tag" ] && { log "$tag done(skip)"; exit 0; }

# ---- 等 a6 权重生成完成 ----
while true; do
  if [ -f /tmp/a6_edit.exit ]; then
    grep -q "EXIT=0" /tmp/a6_edit.exit || { log "✗ a6 权重生成失败(见 /tmp/a6_edit.log)"; exit 1; }
    break
  fi
  sleep 60
done
MODEL=$(ls -dt /mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-a6-* | head -1)
log "a6 权重就绪:$MODEL"

# ---- 等主链(a2~a5)结束 ----
while pgrep -f compare_ot_20261211 > /dev/null; do sleep 120; done
log "主链已结束,a6 接力"

free_hbm() {
    npu-smi info 2>/dev/null | python3 -c "
import sys, re
hbm = re.findall(r'(\d+)\s*/\s*98304', sys.stdin.read())
print('free' if len(hbm) == 8 and all(int(x) < 10000 for x in hbm) else 'busy')"
}
stable=0
while true; do
    if [ "$(free_hbm)" = "free" ]; then
        stable=$((stable+1)); [ $stable -ge 3 ] && break
    else stable=0; fi
    sleep 60
done

stop_serve() {
    ps aux | grep -E "vllm serve|VLLM::|EngineCore" | grep -v grep \
        | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 15
    ps aux | grep -E "vllm serve|VLLM::|EngineCore" | grep -v grep \
        | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 5
}

log "== a6: 起服(vq2a8,$MODEL) =="
stop_serve
MODEL=$MODEL PORT=$PORT MODE=graph MAX_SEQS=32 \
    setsid nohup bash "$VQ/run_w2a8_dp8_ep8.sh" > "$STATE/serve_$tag.log" 2>&1 &

w=0 ok=0
until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; do
    sleep 30; w=$((w+30))
    grep -qE "EngineCore failed|RuntimeError" "$STATE/serve_$tag.log" 2>/dev/null && break
    [ $w -gt 2700 ] && break
done
if curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; then
    ok=$(curl -s -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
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
    log "✗ a6 起服/sanity 失败(见 $STATE/serve_$tag.log)"
    stop_serve; exit 1
fi
log "✓ a6 服务就绪 + sanity 通过(${w}s),开始 aime25 ×3 评测"

( cd "$VQ" && bash tools/tests/run_vq2a8_evalscope_accuracy.sh \
    --model dsv --base-url "http://127.0.0.1:$PORT" \
    --datasets aime25 \
    --offline-data-dir "$EVAL_DATA" \
    --thinking --temperature 1 --top-p 1 --seed 0 --repeats 3 \
    --concurrency 64 --max-tokens 131072 --timeout 7200 \
    --label "otcmp-a6-aime25-r3" \
    --result-dir "$OUT/accuracy_a6" ) >> "$LOG" 2>&1
rc=$?
stop_serve
if [ $rc -eq 0 ]; then
    touch "$STATE/done_$tag"; log "✓ a6 完成 → $OUT/accuracy_a6"
else
    log "✗ a6 评测 rc=$rc(中断,重跑本脚本可续)"; exit 1
fi
