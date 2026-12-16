#!/bin/bash
# =============================================================================
# tu05k top20 目标 追加实验(2026-12-14 用户指示,粒度=目标(层×专家)q 降序 top20):
#   等主链(a2~a6)跑完 → plot_neuron_knee --top 20(神经元列仍按拐点)
#   → edit α=2..6(--top 20) → 逐组 aime25×3
# 产物:权重 → /mnt/share/w00608002/weights/…-edited-tu05kT20-aN-*
#       评测 → $OUT/accuracy_t20_aN
# =============================================================================
set -u
W=/mnt/share/w00608002/work/VPTQ
VQ=$W/vllm-ascend-vq2a8
OT=$VQ/tools/overthinking
DEPLOY=/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8
HESSIAN=/mnt/share/w00608002/weights/hessians/DeepSeek-V4-Flash-calibR9-block32-rot
WORK=$W/output/night_vptq/20261202/ot_work_tu05k            # 主链 measure 产物(复用)
MAIN_STATE=$W/output/overthinking_tu05k_20261214/.state
OUT=$W/output/overthinking_tu05k_20261214
STATE=$OUT/.state_t20
EVAL_DATA=/mnt/share/w00608002/weight/vq2a8-eval-data
PORT=9000
ALPHAS="2 3 4 5 6"
mkdir -p "$STATE"
LOG=$OUT/pipeline_t20.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# ---- 等主链收官 ----
until [ -f "$MAIN_STATE/all_done" ]; do sleep 120; done
log "主链已收官,开始 top20 目标实验"

# ---- T1: 神经元拐点列(top20 目标;备份并保护 k5 版本) ----
if [ ! -f "$STATE/t1.done" ]; then
    cp -n "$WORK/neurons_knee.json" "$WORK/neurons_knee_k5.json.bak"  # 保护主链 5 目标版
    python3 "$OT/plot_neuron_knee.py" --work "$WORK" --deploy "$DEPLOY" \
        --top 20 > "$STATE/t1_knee.log" 2>&1 || { log "T1 失败"; exit 1; }
    mv "$WORK/neurons_knee.json" "$WORK/neurons_knee_top20.json"
    cp "$WORK/neurons_knee_k5.json.bak" "$WORK/neurons_knee.json"     # 还原
    touch "$STATE/t1.done"; log "T1: top20 神经元拐点完成(20 目标)"
fi

# ---- T2: edit α=2..6(CPU;--top 20 即 score.json 降序前 20 目标) ----
for A in $ALPHAS; do
    [ -f "$STATE/done_edit_a$A" ] && { log "T2 a$A done(skip)"; continue; }
    WOUT=/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-tu05kT20-a$A-$(date +%Y%m%d-%H%M%S)
    log "T2: edit α=$A(20 目标) → $WOUT"
    ( cd "$VQ" && VPTQ_REPO=$W/VPTQ OMP_NUM_THREADS=32 \
        python3 tools/overthinking/p50c_apply.py edit \
        --ckpt "$DEPLOY" --work "$WORK" \
        --knee-json "$WORK/neurons_knee_top20.json" \
        --hessian-dir "$HESSIAN" --alpha "$A" --top 20 \
        --output "$WOUT" ) > "$STATE/t2_edit_a$A.log" 2>&1 \
        && touch "$STATE/done_edit_a$A" && echo "$WOUT" > "$STATE/dir_a$A" \
        && log "T2: α=$A 完成" \
        || { log "T2: α=$A 编辑失败(见 $STATE/t2_edit_a$A.log)"; exit 1; }
done

# ---- T3: 逐组评测(与主链同口径,但 seed=-1 不固定;2026-12-14 用户指示) ----
# 先跑 pre 的不固定 seed 对照组,再跑 t20 各 α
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
    ps aux | grep -E "vllm serve|VLLM::|EngineCore" | grep -v grep \
        | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 15
    ps aux | grep -E "vllm serve|VLLM::|EngineCore" | grep -v grep \
        | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 5
}

eval_one() {  # $1=tag $2=MODEL
    local tag=$1 MODEL=$2
    [ -f "$STATE/done_$tag" ] && { log "T3 $tag done(skip)"; return 0; }
    [ -n "$MODEL" ] && [ -d "$MODEL" ] || { log "✗ $tag: 权重标记缺失,中止"; exit 1; }
    wait_npu
    log "== $tag: 起服($MODEL) =="
    stop_serve
    MODEL=$MODEL PORT=$PORT MODE=graph MAX_SEQS=32 \
        setsid nohup bash "$VQ/run_w2a8_dp8_ep8.sh" > "$STATE/serve_$tag.log" 2>&1 &
    local w=0 ok=0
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
    # 结构化 seed 协议(2026-12-15 用户指示):
    #   组内 3 遍 seed 互异(0/1/2,保证组内独立);
    #   跨权重同一遍 seed 相同(repeat i 全组共用 seed_i,可逐遍配对)
    log "✓ $tag 服务就绪(${w}s),开始 aime25 ×3(结构化 seed 0/1/2,每遍独立 run)"
    local rc=0 i SEED
    for i in 1 2 3; do
        SEED=$((i - 1))   # repeat1→seed0, repeat2→seed1, repeat3→seed2
        [ -f "$STATE/eval_${tag}_s$SEED.done" ] && { log "$tag seed$SEED done(skip)"; continue; }
        ( cd "$VQ" && bash tools/tests/run_vq2a8_evalscope_accuracy.sh \
            --model dsv --base-url "http://127.0.0.1:$PORT" \
            --datasets aime25 \
            --offline-data-dir "$EVAL_DATA" \
            --thinking --temperature 1 --top-p 1 --seed $SEED --repeats 1 \
            --concurrency 64 --max-tokens 131072 --timeout 7200 \
            --label "tu05kT20-$tag-aime25-rep$i-seed$SEED" \
            --result-dir "$OUT/accuracy_$tag" ) >> "$LOG" 2>&1
        rc=$?
        [ $rc -eq 0 ] && touch "$STATE/eval_${tag}_s$SEED.done" || break
    done
    stop_serve
    if [ $rc -eq 0 ]; then
        touch "$STATE/done_$tag"; log "✓ $tag 完成(3 遍结构化 seed)→ $OUT/accuracy_$tag"
    else
        log "✗ $tag 评测 rc=$rc(中断,重跑可续)"; exit 1
    fi
}

# pre 结构化 seed 对照组(未编辑 deploy,同样 seed 0/1/2 ×3 遍)
eval_one pre_3s "$DEPLOY"

for A in $ALPHAS; do
    eval_one t20_a$A "$(cat "$STATE/dir_a$A" 2>/dev/null)"
done
touch "$STATE/all_done"
log "top20目标 全链完成"
