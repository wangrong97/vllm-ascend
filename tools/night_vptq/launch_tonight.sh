#!/bin/bash
# 今晚 00:00 启动夜间链(分块 32 路线;部署权重已就绪,走 S1.5/S2)
set +e
TOOLS=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8/tools/night_vptq
OUT=/mnt/share/w00608002/work/VPTQ/output/night_vptq
LOG=$OUT/night_launch.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

now=$(date +%s); t=$(date -d "00:00" +%s)
(( now >= t )) && t=$((t + 86400))
log "调度:等待 00:00(还有 $(( (t - now) / 60 )) 分钟)→ 启动 supervisor+repair"
sleep $((t - now))
# 到点清停止标记再挂
rm -f $OUT/.night_halt $OUT/.repair_agent_stop
setsid nohup bash "${TOOLS}/night_vptq_supervisor.sh" > /dev/null 2>&1 &
setsid nohup bash "${TOOLS}/night_repair_agent.sh" > /dev/null 2>&1 &
log "supervisor + repair agent 已挂(00:00 准点)"
