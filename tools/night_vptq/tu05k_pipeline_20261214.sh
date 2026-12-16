#!/bin/bash
# =============================================================================
# tu=2k 尾窗实验全流程(2026-12-14):
#   P1 measure(tu=500,NPU) → P2 knee(curvature s9) → P3 edit α=2..6(CPU)
#   → P4 逐组 serve+sanity+aime25×3
# 对照组为 20261211 的 tu=36 同 α 各组;pre 基线复用(窗口不影响未编辑权重)。
# 幂等:.state 下 p1/p2/done_edit_aN/done_aN 标记;中断重跑自动续。
# =============================================================================
set -u
W=/mnt/share/w00608002/work/VPTQ
VQ=$W/vllm-ascend-vq2a8
OT=$VQ/tools/overthinking
DEPLOY=/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8
HESSIAN=/mnt/share/w00608002/weights/hessians/DeepSeek-V4-Flash-calibR9-block32-rot
PROBES=$W/output/night_vptq/20261202/probes_final.json  # 2026-12-14 定稿:4 对全过语义关
WORK=$W/output/night_vptq/20261202/ot_work_tu05k   # 新 measure 产物(12-14 清盘后有空间,回共享盘)
OUT=$W/output/overthinking_tu05k_20261214          # 本实验评测产物(用户指示:产物归 output)
STATE=$OUT/.state
EVAL_DATA=/mnt/share/w00608002/weight/vq2a8-eval-data
PORT=9000
ALPHAS="2 3 4 5 6"
mkdir -p "$STATE" "$WORK"
LOG=$OUT/pipeline.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

free_hbm() {
    npu-smi info 2>/dev/null | python3 -c "
import sys, re
hbm = re.findall(r'(\d+)\s*/\s*98304', sys.stdin.read())
print('free' if len(hbm) == 8 and all(int(x) < 10000 for x in hbm) else 'busy')"
}
wait_npu() {  # 连续 3 次空闲才放行(他方任务让卡可能抖动)
    local stable=0
    while true; do
        if [ "$(free_hbm)" = "free" ]; then
            stable=$((stable+1)); [ $stable -ge 3 ] && return 0
        else stable=0; fi
        sleep 60
    done
}
stop_serve() {
    ps aux | grep -E "vllm serve|VLLM::|EngineCore" | grep -v grep \
        | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 15
    ps aux | grep -E "vllm serve|VLLM::|EngineCore" | grep -v grep \
        | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 5
}

# ---------------- P1: measure(tu=500,NPU,~35min) ----------------
if [ ! -f "$STATE/p1.done" ]; then
    log "P1: 等待 NPU → measure(tu=500)"
    wait_npu
    log "P1: NPU 空闲,开始 measure"
    ( cd "$OT" && python3 quant_measure.py \
        --deploy "$DEPLOY" --probes "$PROBES" \
        --work "$WORK" --device npu --tu 500 --ts 24 --top 5 ) \
        > "$STATE/p1_measure.log" 2>&1 \
        && touch "$STATE/p1.done" && log "P1: measure 完成" \
        || { log "P1: measure 失败(见 $STATE/p1_measure.log)"; exit 1; }
else
    log "P1 done(skip)"
fi

# ---------------- P2: knee(目标 + 神经元列,CPU) ----------------
if [ ! -f "$STATE/p2.done" ]; then
    # 2026-12-15 用户指示:目标(层)筛选改用与神经元一致的最大垂距法
    # (distance;plot_target_knee 默认即此法,不再用 curvature s9)
    log "P2: 目标拐点(distance 最大垂距,与神经元同法)"
    python3 "$OT/plot_target_knee.py" --work "$WORK" --method distance \
        >> "$STATE/p2_knee.log" 2>&1 || { log "P2 target 失败"; exit 1; }
    python3 "$OT/plot_neuron_knee.py" --work "$WORK" --deploy "$DEPLOY" \
        --targets-json "$WORK/targets_knee.json" \
        >> "$STATE/p2_knee.log" 2>&1 || { log "P2 neuron 失败"; exit 1; }
    touch "$STATE/p2.done"
    log "P2 完成: $(python3 -c "import json;d=json.load(open('$WORK/targets_knee.json'));print('n_selected=',d['n_selected'],'方法=',d['method'])")"
else
    log "P2 done(skip)"
fi

# ---------------- P3: edit α=2..6(CPU,各 ~12min) ----------------
for A in $ALPHAS; do
    [ -f "$STATE/done_edit_a$A" ] && { log "P3 a$A done(skip)"; continue; }
    WOUT=/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-tu05k-a$A-$(date +%Y%m%d-%H%M%S)  # 2026-12-14 用户指示:权重统一归 weights/
    log "P3: edit α=$A → $WOUT"
    ( cd "$VQ" && VPTQ_REPO=$W/VPTQ OMP_NUM_THREADS=32 \
        python3 tools/overthinking/p50c_apply.py edit \
        --ckpt "$DEPLOY" --work "$WORK" \
        --knee-json "$WORK/neurons_knee.json" \
        --hessian-dir "$HESSIAN" --alpha "$A" \
        --top "$(python3 -c "import json;print(json.load(open('$WORK/targets_knee.json'))['n_selected'])")" \
        --output "$WOUT" ) > "$STATE/p3_edit_a$A.log" 2>&1 \
        && touch "$STATE/done_edit_a$A" && echo "$WOUT" > "$STATE/dir_a$A" \
        && log "P3: α=$A 完成" \
        || { log "P3: α=$A 编辑失败(见 $STATE/p3_edit_a$A.log)"; exit 1; }
done

# ---------------- P4: 逐组评测 ----------------
for A in $ALPHAS; do
    tag=a$A
    [ -f "$STATE/done_$tag" ] && { log "P4 $tag done(skip)"; continue; }
    MODEL=$(cat "$STATE/dir_a$A" 2>/dev/null)
    # 防御(2026-12-14 事故):dir 标记缺失/为空时 MODEL 为空,run 脚本会
    # 静默回退默认 deploy 底本 → 评错对象。空值直接中止,不放行。
    [ -n "$MODEL" ] && [ -d "$MODEL" ] || { log "✗ $tag: 权重目录标记缺失($STATE/dir_a$A),中止"; exit 1; }
    wait_npu
    log "== $tag(tu05k α=$A): 起服($MODEL) =="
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
        log "✗ $tag 起服/sanity 失败(见 $STATE/serve_$tag.log)"
        stop_serve; exit 1
    fi
    log "✓ $tag 服务就绪(${w}s),开始 aime25 ×3"
    ( cd "$VQ" && bash tools/tests/run_vq2a8_evalscope_accuracy.sh \
        --model dsv --base-url "http://127.0.0.1:$PORT" \
        --datasets aime25 \
        --offline-data-dir "$EVAL_DATA" \
        --thinking --temperature 1 --top-p 1 --seed 0 --repeats 3 \
        --concurrency 64 --max-tokens 131072 --timeout 7200 \
        --label "tu05k-$tag-aime25-r3" \
        --result-dir "$OUT/accuracy_$tag" ) >> "$LOG" 2>&1
    rc=$?
    stop_serve
    if [ $rc -eq 0 ]; then
        touch "$STATE/done_$tag"; log "✓ $tag 完成 → $OUT/accuracy_$tag"
    else
        log "✗ $tag 评测 rc=$rc(中断,重跑本脚本可续)"; exit 1
    fi
done
touch "$STATE/all_done"
log "tu05k 全链完成(5/5)"
