#!/bin/bash
# =============================================================================
# tu05k distance-202 实验(2026-12-15,算法新版):
#   目标筛选 = 最大垂距法(与神经元同法,当前 score 上 = 202 目标)
#   写回 = 统一 MXFP4(取消 VQ2 重量化,无需 Hessian)
#   评测 = 结构化 seed(repeat1/2/3 = seed 0/1/2,跨权重一致)+ pre_3s 基线
# 复用主链 measure 产物(probe_stats/score,探针与窗口未变,不重采)。
# 幂等:.state_d202 断点;中断重跑自动续。
# =============================================================================
set -u
W=/mnt/share/w00608002/work/VPTQ
VQ=$W/vllm-ascend-vq2a8
OT=$VQ/tools/overthinking
DEPLOY=/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8
WORK=$W/output/night_vptq/20261202/ot_work_tu05k
OUT=$W/output/overthinking_tu05k_20261214
STATE=$OUT/.state_d202
EVAL_DATA=/mnt/share/w00608002/weight/vq2a8-eval-data
PORT=9000
ALPHAS="2 3 4 5 6"
mkdir -p "$STATE"
LOG=$OUT/pipeline_d202.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# ---------------- D1: 目标拐点(distance)+ 神经元列(202 目标) ----------------
if [ ! -f "$STATE/d1.done" ]; then
    # 备份 k5 版本(若尚未备份)
    cp -n "$WORK/targets_knee.json" "$WORK/targets_knee_k5.json.bak" 2>/dev/null
    cp -n "$WORK/neurons_knee.json" "$WORK/neurons_knee_k5.json.bak" 2>/dev/null
    log "D1: 目标拐点(distance 最大垂距)"
    python3 "$OT/plot_target_knee.py" --work "$WORK" --method distance \
        > "$STATE/d1_knee.log" 2>&1 || { log "D1 target 失败"; exit 1; }
    NSEL=$(python3 -c "import json;print(json.load(open('$WORK/targets_knee.json'))['n_selected'])")
    mv "$WORK/targets_knee.json" "$WORK/targets_knee_dist202.json"
    mv "$WORK/targets_knee.png" "$WORK/targets_knee_dist202.png" 2>/dev/null
    cp "$WORK/targets_knee_k5.json.bak" "$WORK/targets_knee.json"   # 还原 k5
    log "D1: distance 拐点选中 $NSEL 目标,开始神经元列"
    python3 "$OT/plot_neuron_knee.py" --work "$WORK" --deploy "$DEPLOY" \
        --targets-json "$WORK/targets_knee_dist202.json" \
        >> "$STATE/d1_knee.log" 2>&1 || { log "D1 neuron 失败"; exit 1; }
    mv "$WORK/neurons_knee.json" "$WORK/neurons_knee_dist202.json"
    mv "$WORK/neurons_knee.png" "$WORK/neurons_knee_dist202.png" 2>/dev/null
    cp "$WORK/neurons_knee_k5.json.bak" "$WORK/neurons_knee.json"   # 还原 k5
    echo "$NSEL" > "$STATE/nsel"
    touch "$STATE/d1.done"; log "D1 完成($NSEL 目标)"
fi
NSEL=$(cat "$STATE/nsel")

# ---------------- D2: edit α=2..6(CPU,202 目标,统一 MXFP4) ----------------
for A in $ALPHAS; do
    [ -f "$STATE/done_edit_a$A" ] && { log "D2 a$A done(skip)"; continue; }
    WOUT=/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-tu05kD202-a$A-$(date +%Y%m%d-%H%M%S)
    log "D2: edit α=$A($NSEL 目标,MXFP4 写回) → $WOUT"
    ( cd "$VQ" && VPTQ_REPO=$W/VPTQ OMP_NUM_THREADS=32 \
        python3 tools/overthinking/p50c_apply.py edit \
        --ckpt "$DEPLOY" --work "$WORK" \
        --knee-json "$WORK/neurons_knee_dist202.json" \
        --alpha "$A" --top "$NSEL" \
        --output "$WOUT" ) > "$STATE/d2_edit_a$A.log" 2>&1 \
        && touch "$STATE/done_edit_a$A" && echo "$WOUT" > "$STATE/dir_a$A" \
        && log "D2: α=$A 完成" \
        || { log "D2: α=$A 编辑失败(见 $STATE/d2_edit_a$A.log)"; exit 1; }
done

# ---------------- D3: 结构化 seed 评测 ----------------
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
    [ -f "$STATE/done_$tag" ] && { log "D3 $tag done(skip)"; return 0; }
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
    # 结构化 seed:组内 3 遍互异(seed 0/1/2),跨权重同遍一致(2026-12-15 用户指示)
    log "✓ $tag 服务就绪(${w}s),aime25 ×3(结构化 seed 0/1/2)"
    local rc=0 i SEED
    for i in 1 2 3; do
        SEED=$((i - 1))
        [ -f "$STATE/eval_${tag}_s$SEED.done" ] && { log "$tag seed$SEED done(skip)"; continue; }
        # 断点探测:同 label 最新一次 running/failed → --use-cache 原地续跑;
        # finished 但缺 done 标记(落标记前被杀)→ 直接补标记跳过
        local LABEL="d202-$tag-rep$i-seed$SEED" RESUME
        RESUME=$(python3 - "$OUT/accuracy_$tag" "$LABEL" <<'PY'
import json, os, sys
root, label = sys.argv[1], sys.argv[2]
hit = ""
if os.path.isdir(root):
    for name in sorted(os.listdir(root), reverse=True):
        rj = os.path.join(root, name, "run.json")
        if not os.path.isfile(rj):
            continue
        try:
            m = json.load(open(rj))
        except Exception:
            continue
        if m.get("label") == label and m.get("status") in ("running", "failed", "finished"):
            hit = f"{m['status']} {os.path.join(root, name)}"
            break
print(hit)
PY
)
        local STATUS=${RESUME%% *} RDIR=${RESUME#* }
        if [ "$STATUS" = "finished" ] && [ -n "$RDIR" ]; then
            touch "$STATE/eval_${tag}_s$SEED.done"
            log "$tag seed$SEED: 上次已 finished,补标记跳过($RDIR)"
            continue
        fi
        local EXTRA=()
        if [ "$STATUS" = "running" ] || [ "$STATUS" = "failed" ]; then
            EXTRA=(--use-cache "$RDIR")
            log "$tag seed$SEED: 断点续跑 $RDIR"
        fi
        ( cd "$VQ" && bash tools/tests/run_vq2a8_evalscope_accuracy.sh \
            --model dsv --base-url "http://127.0.0.1:$PORT" \
            --datasets aime25 \
            --offline-data-dir "$EVAL_DATA" \
            --thinking --temperature 1 --top-p 1 --seed $SEED --repeats 1 \
            --concurrency 64 --max-tokens 131072 --timeout 7200 \
            --label "$LABEL" \
            --result-dir "$OUT/accuracy_$tag" "${EXTRA[@]}" ) >> "$LOG" 2>&1
        rc=$?
        [ $rc -eq 0 ] && touch "$STATE/eval_${tag}_s$SEED.done" || break
    done
    stop_serve
    if [ $rc -eq 0 ]; then
        touch "$STATE/done_$tag"; log "✓ $tag 完成(3 遍结构化 seed)"
    else
        log "✗ $tag 评测 rc=$rc(中断,重跑可续)"; exit 1
    fi
}

# pre_3s 基线(未编辑 deploy,同协议)
eval_one pre_3s "$DEPLOY"

for A in $ALPHAS; do
    eval_one d202_a$A "$(cat "$STATE/dir_a$A" 2>/dev/null)"
done
touch "$STATE/all_done"
log "distance-202 全链完成"
