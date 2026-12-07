#!/bin/bash
# 2026-12-08 凌晨 05:00 启动夜间链(S7/S8 overthinking 优先 → S4/S5 评测 → S6 汇总)
# 防御:到点先做环境自检(容器可能重置:vptq .pth 丢失则重注入),再清停止标记拉链。
set +e
TOOLS=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8/tools/night_vptq
OUT=/mnt/share/w00608002/work/VPTQ/output/night_vptq
LOG=$OUT/night_launch.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

now=$(date +%s); t=$(date -d "05:00" +%s)
(( now >= t )) && t=$((t + 86400))
log "调度:等待 05:00(还有 $(( (t - now) / 60 )) 分钟)"
sleep $((t - now))

# ---- 环境自检(容器重置防御)----
if ! python3 -c "import vptq" >/dev/null 2>&1; then
    log "env: vptq 丢失,重注入 .pth"
    echo /mnt/share/w00608002/work/VPTQ/VPTQ > \
        /usr/local/python3.11.10/lib/python3.11/site-packages/vptq_dev.pth
fi
python3 -c "import vllm_ascend" >/dev/null 2>&1 \
    || log "env: ⚠️ vllm_ascend import 失败(依赖 editable,若容器重置需人工恢复)"

# 到点清停止标记再挂
rm -f $OUT/.night_halt $OUT/.repair_agent_stop
setsid nohup bash "${TOOLS}/night_vptq_supervisor.sh" > /dev/null 2>&1 &
setsid nohup bash "${TOOLS}/night_repair_agent.sh" > /dev/null 2>&1 &
log "supervisor + repair agent 已挂(05:00 准点;顺序 S7→S8→S4→S5→S6)"
