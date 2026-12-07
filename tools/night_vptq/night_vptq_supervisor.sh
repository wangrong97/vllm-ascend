#!/bin/bash
# 夜间链守护(night3 强化版模式):
#   * main 不在且未 finished → 60s 内重拉(偶发故障自愈,含 killer);
#   * 空转熔断:30min 内拉起 ≥3 次仍未存活 = 确定性失败 → 内联 autofix
#     (已知症状:third_party 空壳 / vllm 残进程 / build 脏)→ 修好重试;
#     未知症状 → touch .night_halt 停止空转,晨起排障后 rm 再启。
OUT=/mnt/share/w00608002/work/VPTQ/output/night_vptq
TOOLS=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8/tools/night_vptq
EPLB=/mnt/share/w00608002/work/eplb/vllm-ascend
VQ=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8
LOG="${OUT}/night_supervisor.log"
LAUNCHES="${OUT}/.night_launch_times"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "${LOG}"; }
mkdir -p "${OUT}"

autofix() {   # 已知症状幂等修复;返回 0=修了点什么,1=没招
    local fixed=0
    # ① vllm 残进程 / HCCL 脏状态
    if pgrep -f "vllm serve|VLLM:[:]:" >/dev/null 2>&1; then
        log "autofix: 清 vllm 残进程(+60s 缓冲)"
        pkill -f "vllm serve" 2>/dev/null; sleep 10
        pkill -9 -f "VLLM:[:]:" 2>/dev/null; pkill -9 -f "vllm serve" 2>/dev/null
        sleep 60; fixed=1
    fi
    # ② third_party 空壳(makeself/abseil/ascend_protobuf/json/pkg)
    local n_empty=0 d
    for d in makeself abseil-cpp ascend_protobuf json pkg; do
        [ -d "$VQ/csrc/third_party/$d" ] && \
            [ -z "$(ls -A "$VQ/csrc/third_party/$d" 2>/dev/null)" ] && \
            n_empty=$((n_empty+1))
    done
    if [ $n_empty -gt 0 ]; then
        log "autofix: 从 eplb 补齐 $n_empty 个空壳 third_party"
        for d in makeself abseil-cpp ascend_protobuf json pkg; do
            cp -r "$EPLB/csrc/third_party/$d/." "$VQ/csrc/third_party/$d/" \
                2>/dev/null
        done
        fixed=1
    fi
    # ③ vptq_dev.pth 丢失(环境又被重置)
    SP=/usr/local/python3.11.10/lib/python3.11/site-packages
    if [ ! -f "$SP/vptq_dev.pth" ]; then
        log "autofix: 重建 vptq_dev.pth"
        echo /mnt/share/w00608002/work/VPTQ/VPTQ > "$SP/vptq_dev.pth"; fixed=1
    fi
    # ④ collect 反复 dspark TypeError(0731 config 中毒;2026-12-02 夜的坑)
    local HLOG=/mnt/share/w00608002/weights/hessians/DeepSeek-V4-Flash-calibR9-rot/collect.log
    local DCFG=/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-bf16-absorbed-block32/inference/config.json
    if grep -q "unexpected keyword argument 'dspark" "$HLOG" 2>/dev/null \
       && [ -f "$DCFG" ]; then
        log "autofix: 剔除稠密源 config 的 dspark 字段"
        python3 - "$DCFG" >> "${LOG}" 2>&1 <<'PY'
import json, sys
p = sys.argv[1]
cfg = json.load(open(p))
drop = [k for k in cfg if k.startswith("dspark_")]
for k in drop:
    cfg.pop(k)
json.dump(cfg, open(p, "w"), indent=1)
print(f"autofix: dropped {drop}")
PY
        fixed=1
    fi
    [ $fixed -eq 1 ] && return 0
    log "autofix: 无已知症状可修(未知原因)"
    return 1
}

while true; do
    if [[ -f "${OUT}/.night_finished" ]]; then
        log "全部完成, 退出"; exit 0
    fi
    if [[ -f "${OUT}/.night_halt" ]]; then
        log "halt 存在(熔断过);排障后 rm ${OUT}/.night_halt 再启本脚本"
        exit 0
    fi
    if ! pgrep -f "night_vptq_mai[n]" >/dev/null 2>&1; then
        now=$(date +%s)
        touch "${LAUNCHES}"
        awk -v cutoff=$((now - 1800)) '$1 >= cutoff' "${LAUNCHES}" \
            > "${LAUNCHES}.tmp" 2>/dev/null
        mv "${LAUNCHES}.tmp" "${LAUNCHES}"
        n_recent=$(wc -l < "${LAUNCHES}")
        if (( n_recent >= 3 )); then
            log "空转:30min 内拉起 ${n_recent} 次 → autofix"
            if autofix; then
                log "autofix 有动作,清零计数重试"
                : > "${LAUNCHES}"
            else
                log "熔断:touch .night_halt"
                touch "${OUT}/.night_halt"
                exit 1
            fi
        fi
        echo "${now}" >> "${LAUNCHES}"
        log "main 不在,拉起(30min 内第 $(wc -l < "${LAUNCHES}") 次)"
        setsid nohup bash "${TOOLS}/night_vptq_main.sh" > /dev/null 2>&1 &
    fi
    sleep 60
done
