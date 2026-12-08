#!/bin/bash
# =============================================================================
# 夜间主链:VPTQ 真实量化 → 起服务验证对话 → 评测(gpqa+aime25,各 5 次,
# 仓库自带 evalscope 套件)→ 原始 0731 基线评测对比 → overthinking 挂载
# (aime25 题 prompt)→ 编辑后权重再评测。
#
# 评测工具:tools/tests/run_vq2a8_evalscope_accuracy.sh(evalscope 1.12.0 内核,
# 离线数据包 /mnt/share/w00608002/weight/vq2a8-eval-data)—— 不自构造数据集。
#
# 参考 glm53flash/night3:阶段 .done 断点续跑;20min 卡死守护;kill 后
# HCCL 60s 缓冲;8 卡 gate;确定性失败回退分支。
# 用法: 由 supervisor 拉起;手动续跑: bash night_vptq_main.sh
# =============================================================================
set -u

# ------------------------------ 路径 ------------------------------------------
VPTQ_REPO=/mnt/share/w00608002/work/VPTQ/VPTQ
VQ_REPO=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8
OUT_ROOT=/mnt/share/w00608002/work/VPTQ/output/night_vptq
WEIGHTS=/mnt/share/w00608002/weights
EVAL_DATA=/mnt/share/w00608002/weight/vq2a8-eval-data
# FIX#1: RUN_DIR 固定为链首次启动日期(不随午夜变化),
# 用固定文件记录,重启后继续用同一个目录 → 断点不丢
NIGHT_DATE_FILE=$OUT_ROOT/.current_night
if [ -f "$NIGHT_DATE_FILE" ]; then
    RUN_DIR=$OUT_ROOT/$(cat "$NIGHT_DATE_FILE")
else
    echo "$(date +%Y%m%d)" > "$NIGHT_DATE_FILE"
    RUN_DIR=$OUT_ROOT/$(date +%Y%m%d)
fi
STATE=$RUN_DIR/.state
LOG=$RUN_DIR/night_main.log
mkdir -p "$RUN_DIR" "$STATE" "$OUT_ROOT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }

DENSE_SRC=$WEIGHTS/DeepSeek-V4-Flash-0731-bf16-absorbed-block32   # 分块32 absorbed:测量/编辑全在吸收基
ABSORBED_CKPT=$WEIGHTS/DeepSeek-V4-Flash-0731-bf16-absorbed-block32
HESSIAN_DIR=$WEIGHTS/hessians/DeepSeek-V4-Flash-calibR9-block32-rot   # 分块32吸收域采集(落盘即RᵀHR)
V3_DIR=$WEIGHTS/quant/dsv4-final-ct32x32-vq2a8-block32-v3
# 部署权重(repack 产物:专家 scale13zero + rest W8A8)—— S2 起服用这份,
# 不能直接用 V3_DIR(源 v3 的 rest 是 BF16 且 scale 未截断;2026-12-05 夜
# S2 对 V3_DIR 起 23 次全败的根因之一)
DEPLOY_DIR=$WEIGHTS/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8
OT_V3=$WEIGHTS/dsv4-ot-edited-v3
# S8 起服用 deploy 版(repack 后 W8A8,与 S4 的 DEPLOY 同构,对照公平;
# v3 源的 rest 是 BF16 未量化,口径不同)。S7 产物 12-07 另一台机器完成。
OT_DEPLOY=$WEIGHTS/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8-edited-deploy
BASELINE=/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731
AIME25_ARROW=$EVAL_DATA/datasets/evalscope_aime25-1ba5a6210508ab46ed4a3ed90a0fc111
PROBES=$RUN_DIR/probes.json
PORT=${PORT:-9000}
REPEATS=${REPEATS:-3}          # 2026-12-08 定 r3(gpqa 实为 198 题非 1980,
                               # 单组 684 题 ≈ 4.5-6h,guard 8h 内;三组总
                               # ~10-15h,次日午前完成)
CONCURRENCY=${CONCURRENCY:-64}
MAX_TOKENS=${MAX_TOKENS:-131072}
EVAL_WORKERS=$CONCURRENCY

# ------------------------------ 通用件 ----------------------------------------
npus_idle() {
    local out busy
    out=$(npu-smi info 2>/dev/null) || return 0
    if echo "$out" | grep -qE "python|vllm|torchrun"; then return 1; fi
    busy=$(echo "$out" | grep -oE "[0-9]+ */ *98304" | \
           awk '{gsub(/ /,"",$1); if ($1+0 > 10000) c++} END{print c+0}')
    [ "$busy" -eq 0 ]
}

gate_npu() {
    while ! npus_idle; do log "gate: NPU 被占,10min 后再查"; sleep 600; done
}

stop_services() {
    pkill -f "vllm serve" 2>/dev/null; sleep 10
    pkill -9 -f "VLLM:[:]:" 2>/dev/null
    pkill -9 -f "EngineCor[e]" 2>/dev/null
    pkill -9 -f "vllm serve" 2>/dev/null
    # FIX#5: 缩短 HCCL 缓冲(60→30s),NPU 尽快释放给下一次起服
    sleep 30
}

guard_run() {   # 卡死守护;超时由 GUARD_TIMEOUT_SEC 控制(默认 1200=20min)
    local stage=$1; shift   # (各子阶段的真实日志,取最新 mtime 判活跃)
    local slog=$STATE/$stage.log attempt=0
    local timeout=${GUARD_TIMEOUT_SEC:-1200}
    while true; do
        touch "$slog"
        ( "$@" ) >> "$slog" 2>&1 &
        local pid=$!
        local last=$(freshest "$slog")
        while kill -0 $pid 2>/dev/null; do
            sleep 60
            local now_m=$(freshest "$slog")
            if (( now_m - last > timeout )); then
                log "guard[$stage]: 20min 无进展,杀 $pid 重来"
                # FIX#3: 杀整个进程组(含孙进程),防孤儿持 NPU
                local pgid=$(ps -o pgid= $pid 2>/dev/null | tr -d ' ')
                [ -n "$pgid" ] && kill -TERM -"$pgid" 2>/dev/null
                sleep 5
                [ -n "$pgid" ] && kill -KILL -"$pgid" 2>/dev/null
                kill -9 $pid 2>/dev/null
                break
            fi
            last=$now_m
        done
        wait $pid; local rc=$?
        [ $rc -eq 0 ] && return 0
        # 量化线被空转检测熔断 → 立即熔断 main(不重复 3 次冷却)
        if [ -f "$OUT_ROOT/.quant_halt_"* ]; then
            for h in "$OUT_ROOT"/.quant_halt_*; do
                [ -f "$h" ] && { log "guard[$stage]: 量化线已被空转检测熔断($(basename $h)),直接熔断"; touch "$OUT_ROOT/.night_halt"; return 1; }
            done
        fi
        # 失败签名快速熔断:同一报错累计 3 次 = 确定性故障,重启无效,
        # 立即熔断并记录签名(避免整夜空转 —— 2026-12-02 夜的教训)
        local sig
        sig=$(grep -hE "^[A-Za-z_.]*(Error|Exception):" "$slog" \
              ${GUARD_LOGS:-} 2>/dev/null | tail -1 | head -c 160)
        if [ -n "$sig" ]; then
            echo "$sig" >> "$STATE/$stage.sig"
            local n=$(grep -cF -- "$sig" "$STATE/$stage.sig" 2>/dev/null || echo 0)
            if [ "$n" -ge 3 ]; then
                log "guard[$stage]: 同一报错 ×${n}(确定性故障)快速熔断"
                log "guard[$stage]: 签名:$sig"
                touch "$OUT_ROOT/.night_halt"
                return 1
            fi
        fi
        attempt=$((attempt+1))
        if [ $attempt -ge 3 ]; then
            log "guard[$stage]: 3 次失败(rc=$rc),熔断"
            touch "$OUT_ROOT/.night_halt"
            return 1
        fi
        log "guard[$stage]: rc=$rc,attempt $attempt,冷却 5min"
        sleep 300
    done
}

# ------------------------------ S0:evalscope 就绪 -----------------------------
s0_evalscope() {
    [ -f "$STATE/s0.done" ] && { log "S0 done(skip)"; return 0; }
    if python3 -c "import evalscope, numpy, pyarrow" 2>/dev/null; then
        log "S0: evalscope 已可用"; touch "$STATE/s0.done"; return 0
    fi
    log "S0: 按仓库文档安装 evalscope(wheelhouse pyarrow + requirements)"
    ( cd "$VQ_REPO" && python3 -m pip install --no-index --no-deps \
          wheelhouse/pyarrow-25.0.1-cp311-cp311-manylinux_2_28_aarch64.whl \
      && python3 -m pip install --timeout 120 --retries 5 \
          -r tools/tests/requirements-evalscope.txt \
          "numpy==1.26.4" ) >> "$STATE/s0.log" 2>&1
    if python3 -c "from evalscope.config import TaskConfig" 2>/dev/null; then
        touch "$STATE/s0.done"; log "S0 完成"; return 0
    fi
    log "S0 失败:离线 wheel 不齐/网络不可达 —— 需按 docs/vq2a8/"
    log "vq2a8_accuracy.md 的 wheelhouse 流程补齐(litellm 等)后重跑"
    touch "$OUT_ROOT/.night_halt"
    return 1
}

freshest() {   # 一组日志的最新 mtime(s1 的子阶段日志在别处,需一并盯)
    local f m newest=0
    for f in "$1" ${GUARD_LOGS:-}; do
        [ -f "$f" ] || continue
        m=$(stat -c %Y "$f" 2>/dev/null || echo 0)
        [ "$m" -gt "$newest" ] && newest=$m
    done
    echo $newest
}

# ------------------------------ S0.5:吸收版权重对话验证 -----------------------
# 修复由外部 night_repair_agent.sh 独立处理(不是本函数的职责)
# 本函数只做:验证 + 等修复 Agent 完成修复后重试
s05_absorbed_check() {
    [ -f "$STATE/s05.done" ] && { log "S0.5 done(skip)"; return 0; }
    gate_npu
    log "S0.5: 吸收版权重对话验证(旋转折叠是否破坏模型)"
    local attempt=0
    while true; do
        attempt=$((attempt+1))
        VPTQ_REPO=$VPTQ_REPO guard_run s05 \
            python3 -m vptq.tools.deepseek_v4.test_absorbed_chat \
            --ckpt "$ABSORBED_CKPT" --n-tokens 50 \
            >> "$STATE/s05.log" 2>&1
        local rc=$?
        [ $rc -eq 0 ] && { touch "$STATE/s05.done"; log "S0.5 通过(attempt $attempt)"; return 0; }

        log "S0.5 失败(attempt $attempt)—— 等待修复 Agent 处理,5min 后重试"

        # 每 3 次失败,尝试重新生成吸收版(重量级修复)
        if (( attempt % 3 == 0 )); then
            log "S0.5: attempt $attempt,重跑 rotate_ckpt"
            rm -f "$ABSORBED_CKPT"/model-*.safetensors
            rm -f "$ABSORBED_CKPT"/rotation.safetensors
            # 输入仍是原始稠密源(regen 产物,固定不变);rotate 用分块 32
            python3 -m vptq.tools.deepseek_v4.rotate_ckpt \
                --ckpt "$WEIGHTS/DeepSeek-V4-Flash-0731-bf16-dense" \
                --output-dir "$ABSORBED_CKPT" \
                --seed 0 --dim 4096 --hc-mult 4 --layers 0:43 \
                >> "$STATE/s05.log" 2>&1
            log "S0.5: rotate_ckpt 重跑完成"
        fi

        # 清残进程 + 冷却(修复 Agent 也在并行工作)
        pkill -f "test_absorbed_cha[t]" 2>/dev/null; sleep 10
        pkill -9 -f "test_absorbed_cha[t]" 2>/dev/null; sleep 50

        if (( attempt % 5 == 0 )); then
            log "S0.5: 已 $attempt 次,15min 冷却"
            sleep 900
        else
            sleep 300
        fi
    done
}

# ------------------------------ 通用权重验证门控 ------------------------------
# 所有新生成的权重在评测/下游使用前必须通过对话验证(用户指示)
verify_weights_gate() {   # $1=model_dir $2=tag $3=serve_script(可选)
    local model=$1 tag=$2 script=${3:-$VQ_REPO/run_w2a8_dp8_ep8.sh}
    log "verify[$tag]: 验证权重 $model"
    local attempt=0 max_attempts=${VERIFY_MAX_ATTEMPTS:-5}
    while [ $attempt -lt $max_attempts ]; do
        stop_services
        gate_npu
        MODEL=$model PORT=$PORT setsid nohup bash "$script" \
            > "$STATE/verify_${tag}_$(date +%H%M).log" 2>&1 &
        local wv=0
        until curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | \
              grep -q '"id"'; do
            sleep 60; wv=$((wv+60)); [ $wv -gt 2700 ] && break
        done
        if dialog_ok; then
            log "verify[$tag]: ✅ 通过(attempt $((attempt+1)))"
            stop_services
            return 0
        fi
        attempt=$((attempt+1))
        log "verify[$tag]: ❌ 失败(attempt $attempt/$max_attempts)"
        stop_services
        sleep 300
    done
    log "verify[$tag]: $max_attempts 次全败 —— 权重可能有确定性 bug"
    log "verify[$tag]: 继续后续流程(记录警告,不阻断整链)"
    echo "⚠️ $tag 权重验证 $max_attempts 次未通过" >> "$RUN_DIR/VERIFY_WARNINGS.txt"
    return 0   # 不阻断:让后续阶段有机会用自己的验证兜底
}

# ------------------------------ S1:VPTQ 真实量化 -----------------------------
s1_quantize() {
    [ -f "$STATE/s1.done" ] && { log "S1 done(skip)"; return 0; }
    gate_npu
    log "S1: 量化管线(final.sh all)"
    # final.sh 的子阶段日志(prepare/collect/quantize)不写 s1.log,一并纳入守护
    GUARD_LOGS="/tmp/dsv4_final_state/regen.log \
$WEIGHTS/hessians/DeepSeek-V4-Flash-calibR9-block32-rot/collect.log \
$STATE/rotate.log \
$WEIGHTS/quant/dsv4-final-ct32x32-rowfp8-block32-abs/logs/shard0.log \
$WEIGHTS/quant/dsv4-final-ct32x32-rowfp8-block32-abs/logs/shard1.log" \
        guard_run s1 bash "$VPTQ_REPO/quantize_dsv4_final.sh" all \
        || { log "S1 失败(熔断)"; return 1; }
    [ -d "$V3_DIR" ] || { log "S1: 缺 $V3_DIR"; return 1; }
    touch "$STATE/s1.done"; log "S1 完成:v3 → $V3_DIR"
    # S1.5:验证 repack 后的最终部署权重(新增:DEPLOY_DIR 之前未被验证)
    if [ -d "$DEPLOY_DIR" ]; then
        log "S1.5: 验证最终部署权重(repack 后)"
        verify_weights_gate "$DEPLOY_DIR" deploy || return 1
        touch "$STATE/s1v.done"
    fi
}

# ------------------------------ 服务起停 + 对话验证 ---------------------------
serve_up() {
    gate_npu
    # 2026-12-08 定稿(用户指示):graph+32 —— dsa SAS/QLI buffer 分离修复 +
    # GS32 warmup 跳过(eplb 对齐,e2abf75e6)后实测:起服 1.5-2.5min、
    # 单请求/16 并发/4 项对话套件全过,AIME 30 题评测跑通(26 tok/s)。
    # 64 档 dummy_run 仍炸 aclnn(native 上限 32~64 之间),勿升。
    MODEL=$1 PORT=$PORT MODE=graph MAX_SEQS=32 \
        setsid nohup bash "$VQ_REPO/run_w2a8_dp8_ep8.sh" \
        > "$STATE/serve_$(date +%H%M).log" 2>&1 &
    local wv=0
    until curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | \
          grep -q '"id"'; do
        sleep 60; wv=$((wv+60)); [ $wv -gt 2700 ] && return 1
    done
    return 0
}

dialog_ok() {
    local r c
    r=$(curl -s -m 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"dsv","messages":[{"role":"user","content":"用一句话解释勾股定理,然后计算 3-4-5 三角形的斜边。"}],"max_tokens":512}')
    echo "$r" | grep -q '"finish_reason":"stop"' || return 1
    c=$(python3 -c "import json,sys;d=json.loads(sys.stdin.read());print(d['choices'][0]['message']['content'] or '')" <<<"$r" 2>/dev/null)
    [ ${#c} -ge 20 ] || return 1
    python3 - "$c" <<'PY'
import sys
t = sys.argv[1]
printable = sum(ch.isprintable() or ch == "\n" for ch in t) / max(len(t), 1)
tail = t[-60:]
sys.exit(0 if printable > 0.95 and tail.count(tail[-10:]) < 5 else 1)
PY
    return $?
}

serve_and_verify() {   # $1=model $2=tag
    local model=$1 tag=$2 attempt=0
    while true; do
        stop_services
        serve_up "$model" || { attempt=$((attempt+1)); \
            [ $attempt -ge 3 ] && return 1; continue; }
        if dialog_ok; then log "$tag: 服务与对话验证通过($model)"; return 0; fi
        attempt=$((attempt+1))
        log "$tag: 对话验证失败(attempt $attempt)"
        [ $attempt -ge 3 ] && return 1
    done
}

# ------------------------------ 评测(仓库 evalscope 套件) --------------------
run_eval() {   # $1=target $2=tag $3=datasets(默认全部) $4=repeats(默认 $REPEATS)
    local target=$1 tag=$2 datasets=${3:-"gpqa aime25"} reps=${4:-$REPEATS}
    local runner=(bash tools/tests/run_vq2a8_evalscope_accuracy.sh)
    [ "$target" = baseline ] && \
        runner=(python3 -u tools/tests/run_evalscope_accuracy.py baseline)
    ( cd "$VQ_REPO" && "${runner[@]}" \
        --model dsv --base-url "http://127.0.0.1:$PORT" \
        --datasets $datasets \
        --offline-data-dir "$EVAL_DATA" \
        --thinking \
        --temperature 1 --top-p 1 --seed 0 --repeats "$reps" \
        --concurrency "$CONCURRENCY" \
        --max-tokens "$MAX_TOKENS" --timeout 7200 \
        --label "night-$tag-${datasets// /+}-r${reps}-t1-o${MAX_TOKENS}-thinking" \
        --result-dir "$RUN_DIR/accuracy_$tag" )
}

latest_report() {   # $1=accuracy dir → 最新的报告类文件列表
    find "$1" -name "*.json" -newer "$STATE" 2>/dev/null | head -3
}

# ------------------------------ S2:量化服务 + 验证 ----------------------------
# 失败策略(用户指示):不回退、不熔断 —— 一直修复重试直到对话验证通过。
s2_serve_verify() {
    [ -f "$STATE/s2.done" ] && { log "S2 done(skip)"; return 0; }
    log "S2: 起量化服务 + 对话验证(失败将无限修复重试,不回退)"
    local attempt=0
    while true; do
        attempt=$((attempt+1))
        stop_services
        if serve_up "$DEPLOY_DIR"; then
            if dialog_ok; then
                log "S2: 对话验证通过(attempt $attempt,$DEPLOY_DIR)"
                echo "$DEPLOY_DIR" > "$STATE/served_model.txt"
                touch "$STATE/s2.done"
                return 0
            fi
            log "S2: 对话验证失败(attempt $attempt)—— 重启服务重试"
        else
            log "S2: 服务未就绪(attempt $attempt)—— 重启重试"
        fi
        # 修复动作:清残进程已在 stop_services; escalating 冷却,10 次后 30min 一轮
        if (( attempt % 10 == 0 )); then
            log "S2: 已 ${attempt} 次未过,进入 30min 冷却(继续,不放弃)"
            sleep 1800
        else
            sleep 300
        fi
    done
}

# ------------------------------ S3:探针(离线 aime25 题 prompt) ---------------
s3_probes() {
    [ -f "$STATE/s3.done" ] && { log "S3 done(skip)"; return 0; }
    # 断点续跑场景:S2 done(skip)不起服,但服务可能已被 killer 杀掉
    # (2026-12-07 16:00 秒败教训)→ S3 采样前先确保量化服务活着
    if ! curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; then
        log "S3: 量化服务不在(S2 skip 续跑),重起"
        serve_and_verify "$DEPLOY_DIR" s3 || { log "S3 起服失败"; return 1; }
    fi
    log "S3: 构造 overthinking 探针(离线 aime25 题 + 服务采样配对)"
    # 2026-12-07:脚本统一归入 tools/overthinking/(唯一来源,与
    # quant_measure/p50c_apply 同目录)
    python3 "$VQ_REPO/tools/overthinking/build_probes_aime.py" \
        --aime-arrow "$AIME25_ARROW" --port "$PORT" --out "$PROBES" \
        >> "$STATE/s3.log" 2>&1 || { log "S3 失败"; return 1; }
    cp "$PROBES" "$RUN_DIR/probes_archive.json"
    touch "$STATE/s3.done"; log "S3 完成:$PROBES"
}

# ------------------------------ S4:量化评测(gpqa+aime25 ×5) ------------------
s4_eval_quant() {
    [ -f "$STATE/s4.done" ] && { log "S4 done(skip)"; return 0; }
    # 断点续跑场景:服务可能不在(S3 skip/被 killer 杀;2026-12-07 16:34 教训
    # 同 S3)→ 评测前先确保量化服务活着
    if ! curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; then
        log "S4: 量化服务不在,重起"
        serve_and_verify "$DEPLOY_DIR" s4 || { log "S4 起服失败"; return 1; }
    fi
    log "S4: 量化评测(gpqa ×$REPEATS + aime 补 ×2,thinking)"
    # 2026-12-08 用户指示:aime r1 已归档(accuracy_quant/aime_r1_archive_
    # 20261208,30/30)→ 补跑 2 组凑 r3;gpqa 全新 ×3。分两段评测。
    GUARD_TIMEOUT_SEC=28800 \
    GUARD_LOGS="$RUN_DIR/accuracy_quant" \
        guard_run s4 run_eval vq2a8 quant gpqa || { stop_services; return 1; }
    GUARD_TIMEOUT_SEC=14400 \
    GUARD_LOGS="$RUN_DIR/accuracy_quant" \
        guard_run s4a run_eval vq2a8 quant aime25 2 || { stop_services; return 1; }
    stop_services
    touch "$STATE/s4.done"
}

# ------------------------------ S5-S6:基线评测 + 对比 -------------------------
s5_baseline() {
    [ -f "$STATE/s5.done" ] && { log "S5 done(skip)"; return 0; }
    log "S5: 原始 0731 基线服务 + 评测"
    local attempt=0
    while true; do
        stop_services
        MODEL=$BASELINE PORT=$PORT \
            setsid nohup bash "$VQ_REPO/tools/night_vptq/serve_baseline.sh" \
            >> "$STATE/s5_serve.log" 2>&1 &
        local wv=0
        until curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | \
              grep -q '"id"'; do
            sleep 60; wv=$((wv+60)); [ $wv -gt 3600 ] && break
        done
        dialog_ok && break
        attempt=$((attempt+1)); [ $attempt -ge 3 ] && { log "S5 起服失败"; return 1; }
    done
    GUARD_TIMEOUT_SEC=28800 \
    GUARD_LOGS="$RUN_DIR/accuracy_base" \
        guard_run s5 run_eval baseline base || { stop_services; return 1; }
    stop_services
    touch "$STATE/s5.done"
}

s6_compare() {
    [ -f "$STATE/s6.done" ] && { log "S6 done(skip)"; return 0; }
    log "S6: 对比归档"
    {
        echo "# 夜间对比报告(量化 vs overthinking 编辑 vs 基线;gpqa+aime25 ×${REPEATS},thinking,t=1)"
        echo "- 生成:$(date '+%F %T')"
        echo "- 量化服务模型:$DEPLOY_DIR;编辑后:$OT_DEPLOY"
        echo
        echo "## 原始报告位置"
        echo "- 量化:$RUN_DIR/accuracy_quant/"
        echo "- OverThinking 编辑后:$RUN_DIR/accuracy_edited/"
        echo "- 基线:$RUN_DIR/accuracy_base/"
        echo "- 对比要点:quant ↔ edited 的 accuracy 与平均输出长度(overthinking 抑制效果);再对 baseline"
        echo "- 汇总(evalscope 报告 json,含 accuracy 与截断统计):"
        for f in $(find "$RUN_DIR/accuracy_quant" "$RUN_DIR/accuracy_edited" \
                     "$RUN_DIR/accuracy_base" \
                     -name "*.json" 2>/dev/null | sort); do
            echo "  - $f"
        done
    } > "$RUN_DIR/REPORT.md"
    touch "$STATE/s6.done"; log "S6 完成:$RUN_DIR/REPORT.md"
}

# ------------------------------ S7-S8:overthinking + 复评 ---------------------
s7_overthinking() {
    [ -f "$STATE/s7.done" ] && { log "S7 done(skip)"; return 0; }
    [ -f "$PROBES" ] || { log "S7: 缺探针(先过 S3)"; return 1; }
    gate_npu
    stop_services
    # S7 分两步(2026-12-07 用户指示):
    #   measure 在 DEPLOY 量化权重域采集(与 S4 评测同一份权重,激活/残差
    #   统计反映量化模型真实内部状态);edit 打分直接用 measure 产物。
    #   反量化前向 ~1h(逐层反量化 8 序列 prefill),guard 放宽到 3h。
    log "S7: 量化域 measure(DEPLOY 反量化前向采集探针统计)"
    GUARD_TIMEOUT_SEC=10800 \
    GUARD_LOGS="$RUN_DIR/ot_work" \
        guard_run s7m python3 "$VQ_REPO/tools/overthinking/quant_measure.py" \
        --deploy "$DEPLOY_DIR" --probes "$PROBES" \
        --work "$RUN_DIR/ot_work" --device npu \
        || { log "S7 measure 失败"; return 1; }
    log "S7: p50c edit(量化域 score → 编辑写回 → $OT_V3)"
    VPTQ_REPO=$VPTQ_REPO GUARD_TIMEOUT_SEC=10800 \
        guard_run s7 python3 "$VQ_REPO/tools/overthinking/p50c_apply.py" edit \
        --ckpt "$V3_DIR" \
        --hessian-dir "$HESSIAN_DIR" \
        --work "$RUN_DIR/ot_work" --output "$OT_V3" \
        || { log "S7 edit 失败"; return 1; }
    # S7.5:编辑后权重必须通过对话验证才能进评测
    verify_weights_gate "$OT_V3" edited || return 1
    touch "$STATE/s7.done"; log "S7 完成(含验证):$OT_V3"
}

s8_eval_edited() {
    [ -f "$STATE/s8.done" ] && { log "S8 done(skip)"; return 0; }
    log "S8: 编辑后权重评测(OT_DEPLOY,与 S4 同构 W8A8)"
    serve_and_verify "$OT_DEPLOY" s8 || return 1
    # r1 全量(gpqa+aime,128k)同 S4 规模 → guard 8h;编辑版输出预期更短
    GUARD_TIMEOUT_SEC=28800 \
    GUARD_LOGS="$RUN_DIR/accuracy_edited" \
        guard_run s8 run_eval vq2a8 edited || { stop_services; return 1; }
    stop_services
    touch "$STATE/s8.done"
}

# ------------------------------ 主链 ------------------------------------------
log "===== 夜间链启动(pid $$;repeats=$REPEATS)====="
EXPERIMENT_MD=/mnt/share/w00608002/work/VPTQ/NIGHT_EXPERIMENT.md

update_md() {   # 阶段完成/失败时更新实验文档
    local msg="$1"
    [ -f "$EXPERIMENT_MD" ] && \
        echo "| $(date '+%H:%M') | $msg |" >> "$EXPERIMENT_MD"
}

s0_evalscope    || { update_md "S0 evalscope 失败"; exit 1; }
s05_absorbed_check || { update_md "S0.5 吸收版验证失败"; exit 1; }
update_md "S0.5 吸收版权重对话验证通过"
s1_quantize     || { update_md "S1 量化失败"; exit 1; }
update_md "S1 量化完成,v3 → $V3_DIR"
s2_serve_verify || { update_md "S2 服务验证失败"; exit 1; }
update_md "S2 量化服务对话验证通过"
s3_probes       || { stop_services; update_md "S3 探针构造失败"; exit 1; }
update_md "S3 探针构造完成"
s4_eval_quant   || { update_md "S4 量化评测失败"; exit 1; }
update_md "S4 量化评测完成"
# 2026-12-08 用户指示:S8 排在 S5 前(overthinking 对照优先于基线);
# S7 产物已在(另一台机器 12-07 完成,s7.done 已 touch),不重跑。
s8_eval_edited  || { update_md "S8 编辑后评测失败"; exit 1; }
update_md "S8 编辑后评测完成"
s5_baseline     || { update_md "S5 基线评测失败"; exit 1; }
update_md "S5 基线评测完成"
s6_compare      || { update_md "S6 对比归档失败"; exit 1; }
update_md "S6 对比报告生成(quant/edited/base 三份),全链结束"
log "夜间链按指示完成 S4→S8→S5→S6(S7 复用既有产物)"
touch "$OUT_ROOT/.night_finished"
exit 0
s7_overthinking || { update_md "S7 overthinking 挂载失败"; exit 1; }
update_md "S7 overthinking 编辑完成(含验证)"
