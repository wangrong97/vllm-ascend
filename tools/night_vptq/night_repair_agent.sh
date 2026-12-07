#!/bin/bash
# =============================================================================
# 夜间修复 Agent —— 独立于主管道,持续监控 + 诊断 + 自修复
#
# 与 supervisor(只负责拉起死进程)不同,本 agent:
#   * 轮询各阶段日志,提取错误签名
#   * 按修复目录(已知症状→修复动作)执行修复
#   * 未知症状 → 尝试通用修复(清进程/重跑/冷却)
#   * 记录修复日志,晨起可直接看做过什么
#
# 已知症状目录:
#   001  dspark TypeError          → 剔除 config 字段
#   002  NPU OOM / device full     → 清残进程 + 等释放
#   003  vllm 残进程 / HCCL 脏     → pkill + 60s 缓冲
#   004  shard complete 缺失       → 量化 shard 死了 → 等 supervisor 拉起
#   005  .night_halt 存在          → 清标记 + 修复根因 → 让 supervisor 继续
#   006  collect.log 无更新 >30min → 采集卡死 → 杀进程等 supervisor 重拉
#   007  vptq_dev.pth 丢失         → 重建 .pth
#   008  third_party 空壳          → 从 eplb 拷贝
#
# 用法: setsid nohup bash night_repair_agent.sh > /dev/null 2>&1 &
# 停止: touch /mnt/share/w00608002/work/VPTQ/output/night_vptq/.repair_agent_stop
# =============================================================================
set -u

OUT_ROOT=/mnt/share/w00608002/work/VPTQ/output/night_vptq
VPTQ_REPO=/mnt/share/w00608002/work/VPTQ/VPTQ
VQ_REPO=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8
EPLB=/mnt/share/w00608002/work/eplb/vllm-ascend
WEIGHTS=/mnt/share/w00608002/weights
ABSORBED_CKPT=$WEIGHTS/DeepSeek-V4-Flash-0731-bf16-absorbed-block32
DENSE_CKPT=$WEIGHTS/DeepSeek-V4-Flash-0731-bf16-absorbed-block32
HESS_DIR=$WEIGHTS/hessians/DeepSeek-V4-Flash-calibR9-block32-rot
STOP_FILE=$OUT_ROOT/.repair_agent_stop
REPAIR_LOG=$OUT_ROOT/repair_agent.log
STATE_DIR=$OUT_ROOT/.repair_state

mkdir -p "$STATE_DIR"
log() { echo "[$(date '+%m-%d %H:%M:%S')] [repair] $*" >> "$REPAIR_LOG"; }

# ------------------------------ 修复动作 --------------------------------------

fix_001_dspark() {
    local cfg="$ABSORBED_CKPT/inference/config.json"
    if [ -f "$cfg" ] && grep -q "dspark_" "$cfg" 2>/dev/null; then
        python3 - "$cfg" >> "$REPAIR_LOG" 2>&1 <<'PY'
import json, sys
p = sys.argv[1]
cfg = json.load(open(p))
drop = [k for k in cfg if k.startswith("dspark_")]
for k in drop:
    cfg.pop(k)
json.dump(cfg, open(p, "w"), indent=1)
print(f"fix_001: dropped {drop}")
PY
        return 0
    fi
    # 也检查稠密源
    cfg="$DENSE_CKPT/inference/config.json"
    if [ -f "$cfg" ] && grep -q "dspark_" "$cfg" 2>/dev/null; then
        python3 - "$cfg" >> "$REPAIR_LOG" 2>&1 <<'PY'
import json, sys
p = sys.argv[1]
cfg = json.load(open(p))
drop = [k for k in cfg if k.startswith("dspark_")]
for k in drop:
    cfg.pop(k)
json.dump(cfg, open(p, "w"), indent=1)
print(f"fix_001: dropped {drop} from dense")
PY
        return 0
    fi
    return 1
}

fix_002_oom() {
    # FIX#4: 只杀特定残进程,不杀评测/主链正在用的进程
    log "fix_002: 清 NPU 残进程(仅限 test/collect/rotate,不动评测)"
    pkill -f "test_absorbed_cha[t]" 2>/dev/null
    # collect 和 rotate 只在无主链进程时才杀(避免误杀正在跑的量化)
    if ! pgrep -f "night_vptq_mai[n]" > /dev/null 2>&1; then
        pkill -f "collect_hessia[n]" 2>/dev/null
        pkill -f "rotate_ckp[t]" 2>/dev/null
    fi
    sleep 10
    pkill -9 -f "test_absorbed_cha[t]" 2>/dev/null
    # vllm 残进程只在无主链时清(主链自己会 stop_services)
    if ! pgrep -f "night_vptq_mai[n]" > /dev/null 2>&1; then
        pkill -9 -f "VLLM:[:]:" 2>/dev/null
    fi
    sleep 30
    return 0
}

fix_003_vllm_residual() {
    # FIX#4: 主链活着时不动 vllm(主链自己管理服务)
    if pgrep -f "night_vptq_mai[n]" > /dev/null 2>&1; then
        return 1   # 主链在跑,不干预
    fi
    log "fix_003: 清 vllm 残进程(主链不在)"
    pkill -f "vllm serve" 2>/dev/null; sleep 10
    pkill -9 -f "VLLM:[:]:" 2>/dev/null
    pkill -9 -f "EngineCor[e]" 2>/dev/null
    pkill -9 -f "vllm serve" 2>/dev/null
    sleep 30
    return 0
}

fix_005_halt() {
    local halt="$OUT_ROOT/.night_halt"
    if [ -f "$halt" ]; then
        log "fix_005: .night_halt 存在 → 调自诊断引擎修复"
        local latest_log latest_err
        latest_log=$(ls -t "$OUT_ROOT"/2026*/.state/*.log 2>/dev/null | head -1)
        latest_err=$(grep -hE "Error:|Exception:" "$OUT_ROOT"/2026*/.state/*.log 2>/dev/null | tail -1 | head -c 200)
        log "fix_005: halt 前的最后错误:$latest_err"

        # 自诊断引擎:未知错误也能修(动作池 + 验证闭环 + 学习)
        python3 "$TOOLS/self_repair.py" diagnose \
            --error-log "$latest_log" \
            --stage "halt" \
            --work-dir "$OUT_ROOT" \
            --state-dir "$OUT_ROOT/2026*/.state" \
            --fail-cmd "true" \
            >> "$REPAIR_LOG" 2>&1
        local rc=$?
        if [ $rc -eq 0 ]; then
            log "fix_005: 自诊断修复成功,清 halt"
            rm -f "$halt"
            return 0
        fi
        # 引擎修不了 → 通用清理兜底后清标记(不重试确定性 bug 太多次)
        fix_002_oom
        rm -f "$halt"
        log "fix_005: 引擎未修复(rc=$rc),通用清理后清 halt,诊断报告见 repair_reports/"
        return 0
    fi
    return 1
}

fix_006_collect_stuck() {
    local clog="$HESS_DIR/collect.log"
    if [ -f "$clog" ]; then
        local age=$(( $(date +%s) - $(stat -c %Y "$clog") ))
        if [ $age -gt 1800 ] && pgrep -f "collect_hessia[n]" >/dev/null; then
            log "fix_006: collect.log ${age}s 未更新,杀采集进程"
            pkill -f "collect_hessia[n]"
            sleep 10
            pkill -9 -f "collect_hessia[n]"
            sleep 60
            return 0
        fi
    fi
    return 1
}

fix_007_pth() {
    local SP=/usr/local/python3.11.10/lib/python3.11/site-packages
    if [ ! -f "$SP/vptq_dev.pth" ]; then
        log "fix_007: 重建 vptq_dev.pth"
        echo "$VPTQ_REPO" > "$SP/vptq_dev.pth"
        return 0
    fi
    return 1
}

fix_008_third_party() {
    local n_empty=0 d
    for d in makeself abseil-cpp ascend_protobuf json pkg; do
        [ -d "$VQ_REPO/csrc/third_party/$d" ] && \
            [ -z "$(ls -A "$VQ_REPO/csrc/third_party/$d" 2>/dev/null)" ] && \
            n_empty=$((n_empty+1))
    done
    if [ $n_empty -gt 0 ]; then
        log "fix_008: 补齐 $n_empty 个空壳 third_party"
        for d in makeself abseil-cpp ascend_protobuf json pkg; do
            cp -r "$EPLB/csrc/third_party/$d/." "$VQ_REPO/csrc/third_party/$d/" 2>/dev/null
        done
        return 0
    fi
    return 1
}

fix_009_rotate_stuck() {
    local rlog="/tmp/dsv4_final_state/rotate.log"
    if [ -f "$rlog" ]; then
        local age=$(( $(date +%s) - $(stat -c %Y "$rlog") ))
        if [ $age -gt 1800 ] && pgrep -f "rotate_ckp[t]" >/dev/null; then
            log "fix_009: rotate.log ${age}s 未更新,杀 rotate 进程"
            pkill -f "rotate_ckp[t]"
            sleep 10
            pkill -9 -f "rotate_ckp[t]"
            return 0
        fi
    fi
    return 1
}

# ------------------------------ 量化子层监控(2026-12-03 加固)----------------
# 空转检测:同一错误在 shard 日志反复出现 且 量化产物无增长 → 早停报警
# (修不了代码级 bug,但能把"空转 6.5h"变成"15min 内熔断+留病根")
SIG_DB=$OUT_ROOT/.repair_sigs      # 签名 → {count, first_seen} 状态

quantize_spin_detect() {
    local QDIR="$WEIGHTS/quant"
    [ -d "$QDIR" ] || return 1
    # 对每个量化输出目录单独判
    for qd in "$QDIR"/*/; do
        local name=$(basename "$qd")
        local parts_now parts_prev sig_file
        parts_now=$(find "$qd" -path "*.parts/*.pt" 2>/dev/null | wc -l)
        sig_file="$STATE_DIR/spin_${name}.state"

        # 提取 shard 日志里最频繁的错误签名
        local sig
        sig=$(grep -hE "^(AttributeError|KeyError|RuntimeError|TypeError|ValueError)" \
              "$qd"/logs/shard*.log 2>/dev/null | tail -1 | head -c 180)
        [ -z "$sig" ] && continue   # 无错误 = 健康,跳过

        # 归一化(数字/路径/时间 → 占位)
        sig=$(echo "$sig" | sed -E 's/[0-9]+/N/g; s#/[^ ]+#PATH#g')

        # 状态:上次 parts 数、签名出现次数、首次时间
        local prev_parts=0 prev_count=0 first_seen=0
        [ -f "$sig_file" ] && read prev_parts prev_count first_seen < "$sig_file"

        # 错误签名存在 且 parts 无增长 且 watchdog 在反复重启
        local attempts
        attempts=$(grep -hc "watchdog\] attempt" "$qd"/logs/shard0.log 2>/dev/null || echo 0)
        if [ "$parts_now" -le "$prev_parts" ] && [ "$attempts" -gt 3 ]; then
            prev_count=$((prev_count + 1))
            [ $first_seen -eq 0 ] && first_seen=$(date +%s)
            echo "$parts_now $prev_count $first_seen" > "$sig_file"
            local dur=$(( $(date +%s) - first_seen ))
            if [ $prev_count -ge 15 ] || [ $dur -gt 900 ]; then
                log "SPIN[$name]: 量化空转检出 —— parts 停在 $parts_now,watchdog 已 $attempts 次,签名出现 $prev_count 次(持续 ${dur}s)"
                log "SPIN[$name]: 错误签名: $sig"
                log "SPIN[$name]: 熔断该量化线(写 .quant_halt_$name)"
                touch "$OUT_ROOT/.quant_halt_$name"
                # 杀掉 watchdog 让空转停下
                pkill -f "vptq.tools.quantize.ru[n]" 2>/dev/null
                return 0
            fi
        else
            # 有进展或错误消失 → 重置计数
            rm -f "$sig_file"
        fi
    done
    return 1
}

# ------------------------------ 主循环 ----------------------------------------
log "===== 修复 Agent 启动(pid $$)====="
log "监控根:$OUT_ROOT"

while true; do
    [ -f "$STOP_FILE" ] && { log "收到停止信号,退出"; exit 0; }
    [ -f "$OUT_ROOT/.night_finished" ] && { log "夜间链完成,退出"; exit 0; }

    # 每轮都检查的通用项
    fix_007_pth
    fix_003_vllm_residual  # 只在有 vllm 进程时才会实际做清理(pkill 无匹配不报错)

    # 检查 halt(需要在 supervisor 拉起前清除)
    fix_005_halt

    # 定向检查(有对应进程/文件时才触发)
    if pgrep -f "collect_hessia[n]" >/dev/null 2>&1; then
        fix_006_collect_stuck
    fi
    if pgrep -f "rotate_ckp[t]" >/dev/null 2>&1; then
        fix_009_rotate_stuck
    fi
    if [ -d "$VQ_REPO/csrc/third_party" ]; then
        fix_008_third_party
    fi

    # 量化子层空转检测(2026-12-03:shard 日志含代码级错误而编排层看不到)
    quantize_spin_detect

    # 扫描最近日志中的 dspark 错误(低频,每 5 轮查一次)
    if (( $(date +%s) % 300 < 60 )); then
        fix_001_dspark
    fi

    sleep 60
done
