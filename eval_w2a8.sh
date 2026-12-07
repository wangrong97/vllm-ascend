#!/usr/bin/env bash
# =============================================================================
# DeepSeek-V4-Flash W2A8 评测(ais_bench gpqa / aime)—— 适配 OP2 分支服务
#
# 整理自 eplb 线已跑通的 pipeline S7 评测段(vllm 看护 + 真请求预热 +
# killer 自愈重试),差异:
#   - 旧 /mnt/share/w00608002/benchmark 目录已消失 → ais_bench 的模型/数据集
#     配置用 pip 包内置版本;首次运行在本目录 bootstrap 一个 conf 覆盖
#     (host_port / served-model-name),只覆盖模型端点,数据集原样用包内
#     gpqa_gen_0_shot_cot_chat_prompt / aime2024_gen_0_shot_chat_prompt;
#   - 服务端默认由 run_w2a8_dp8_ep8.sh 提供(PD 混部 DP8 EP8)。
#
# 用法:
#   bash run_w2a8_dp8_ep8.sh &                # 先起服务
#   ROUNDS=3 bash eval_w2a8.sh                 # gpqa/aime 各 3 轮
#   PORT=9001 ROUNDS=1 bash eval_w2a8.sh
# =============================================================================
set -u
cd "$(dirname "$0")"

PORT=${PORT:-9000}
ROUNDS=${ROUNDS:-3}
WORKERS=${WORKERS:-64}       # ais_bench 客户端并发:必须 ≥ 服务端 MAX_SEQS×DP
                             # 才能喂满 batch(服务容量 8×64;不稳可退 32/16)
MAX_OUT_LEN=${MAX_OUT_LEN:-131072}   # 单请求最大输出 token(128k)
SERVE_SH=${SERVE_SH:-./run_w2a8_dp8_ep8.sh}
WORK=${WORK:-./ais_bench_work}
CONF=${CONF:-./ais_bench_conf}
STATE=/tmp/eval_w2a8_state
mkdir -p "$WORK" "$CONF/models/vllm_api" "$STATE"
LOG=/tmp/eval_w2a8.log
log() { echo "[eval $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }

# ---------- bootstrap:模型端点 conf(包内配置 + 端点/输出上限覆盖) ----------
# 每次按当前 env 重新生成(幂等):PORT / MAX_OUT_LEN 改动即时生效
PKG=$(python3 -c "import ais_bench, os; print(os.path.dirname(ais_bench.__file__))")
MC=$CONF/models/vllm_api/vllm_api_general_chat.py
sed -e "s/host_port=8080/host_port=$PORT/" \
    -e 's/model=""/model="dsv"/' \
    -e "s/max_out_len=512/max_out_len=$MAX_OUT_LEN/" \
    "$PKG/benchmark/configs/models/vllm_api/vllm_api_general_chat.py" > "$MC"
echo "[eval] 模型 conf(host_port=$PORT, model=dsv, max_out_len=$MAX_OUT_LEN)→ $MC"

# ---------- vllm 看护:进程在否 + API 通否 + 真请求预热 ----------
vllm_alive() {
    curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'
}
ensure_vllm() {
    if vllm_alive; then return 0; fi
    log "vllm 不在,重启服务($SERVE_SH)"
    setsid nohup bash "$SERVE_SH" > /tmp/vllm_w2a8_restart.log 2>&1 &
    local wv=0
    until vllm_alive; do
        sleep 60; wv=$((wv+60)); [ $wv -gt 2400 ] && { log "服务 40min 未就绪"; return 1; }
    done
    # 真请求预热(API 通 != worker 就绪;失败开轮 = 空轮 —— eplb 线踩坑结论)
    until curl -s -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"dsv","messages":[{"role":"user","content":"ping"}],"max_tokens":4}' \
        2>/dev/null | grep -q '"finish_reason"'; do
        sleep 60; wv=$((wv+60)); [ $wv -gt 3000 ] && { log "预热 50min 失败"; return 1; }
    done
    log "vllm 就绪(含真请求预热)"
}

# ---------- 轮数统计(summary csv 里带 accuracy 且为 gen 模式的算完成轮) ----------
count_done() {
    local n=0 c
    for c in "$WORK"/*/summary/summary_*.csv; do
        [ -f "$c" ] || continue
        if grep -qi "$1" "$c" 2>/dev/null && grep -q "accuracy,gen,[0-9]" "$c" 2>/dev/null; then
            n=$((n+1))
        fi
    done
    echo "$n"
}

# ---------- 主循环:gpqa → aime 各 ROUNDS 轮,killer 自愈 ----------
BASE_G=$(count_done gpqa); BASE_A=$(count_done aime)
log "启动:已有基线 gpqa=$BASE_G aime=$BASE_A,目标各 +$ROUNDS 轮"

DS=gpqa
while true; do
    NG=$(count_done gpqa); NA=$(count_done aime)
    if [ $((NG - BASE_G)) -ge $ROUNDS ] && [ $((NA - BASE_A)) -ge $ROUNDS ]; then
        break
    fi
    if pgrep -f "ais_benc[h] --models" >/dev/null 2>&1; then
        sleep 300; continue                       # 评测在跑,等
    fi
    if [ $((NG - BASE_G)) -lt $ROUNDS ]; then
        DS=gpqa; DSARG=gpqa_gen_0_shot_cot_chat_prompt.py
    else
        DS=aime; DSARG=aime2024_gen_0_shot_chat_prompt.py
    fi
    ensure_vllm || { log "服务不可用,10min 后重试"; sleep 600; continue; }
    log "启动 $DS 轮(新增 gpqa=$((NG-BASE_G)) aime=$((NA-BASE_A)))"
    ( cd "$WORK" && setsid nohup ais_bench \
        --config-dir "$(cd "$(dirname "$0")" && pwd)/ais_bench_conf" \
        --models vllm_api_general_chat \
        --datasets "$DSARG" --mode all --dump-eval-details --merge-ds \
        --max-num-workers "$WORKERS" \
        >> /tmp/aisbench_w2a8.log 2>&1 & )
    sleep 120                                     # 轮间不冷却(09-23 指令)
done
log "全部完成:gpqa=$((NG-BASE_G)) aime=$((NA-BASE_A)) 轮"

# ---------- 汇总 ----------
{
    echo "# W2A8(PD 混部 DP8 EP8)评测汇总"
    echo "- 生成:$(date '+%F %T')  端口:$PORT  模型:$(basename "${MODEL:-DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103}")"
    echo
    echo "## 各轮成绩(数据集, accuracy)"
    for c in "$WORK"/*/summary/summary_*.csv; do
        [ -f "$c" ] && grep -q "accuracy,gen" "$c" 2>/dev/null && \
            tail -n +2 "$c" | awk -F, '{print $1, $5}' && echo "  ($c)"
    done
} > "$WORK/REPORT.md"
log "报告:$WORK/REPORT.md"
echo "完成。报告:$WORK/REPORT.md"
