#!/bin/bash
# 2026-12-11 凌晨 04:00 启动 α=5 夜间任务(用户指示)
# 到点环境自检 → 清停止标记 → 启动 night_a5.sh 总控
set +e
OUT=/mnt/share/w00608002/work/VPTQ/output/night_vptq
LOG=$OUT/night_launch.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

now=$(date +%s); t=$(date -d "04:00" +%s)
(( now >= t )) && t=$((t + 86400))
log "α=5 调度:等待 04:00(还有 $(( (t - now) / 60 )) 分钟)"
sleep $((t - now))

# 环境自检(容器重置防御)
if ! python3 -c "import vptq" >/dev/null 2>&1; then
    log "env: vptq 丢失,重注入 .pth"
    echo /mnt/share/w00608002/work/VPTQ/VPTQ > \
        /usr/local/python3.11.10/lib/python3.11/site-packages/vptq_dev.pth
fi
rm -f $OUT/.night_halt $OUT/.repair_agent_stop

setsid nohup bash /mnt/share/w00608002/work/VPTQ/night_a5.sh > /dev/null 2>&1 &
log "night_a5 总控已启动(pid $!)"
