#!/bin/bash
# 定点启动:等待 01:00 → 挂 supervisor。
# 用法:
#   setsid nohup bash launch_night_vptq.sh > /dev/null 2>&1 &   # 今晚 01:00
#   NOW=1  bash launch_night_vptq.sh                            # 立即(调试/续跑)
set +e
OUT=/mnt/share/w00608002/work/VPTQ/output/night_vptq
TOOLS=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8/tools/night_vptq
LOG=${OUT}/night_launch.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
mkdir -p "$OUT"

if [ "${NOW:-0}" != 1 ]; then
    now=$(date +%s); t=$(date -d "01:00" +%s)
    (( now >= t )) && t=$((t + 86400))
    log "调度:等待 01:00(还有 $(( (t - now) / 60 )) 分钟)"
    sleep $((t - now))
fi
log "挂 supervisor"
setsid nohup bash "${TOOLS}/night_vptq_supervisor.sh" > /dev/null 2>&1 &
log "supervisor 已挂"
