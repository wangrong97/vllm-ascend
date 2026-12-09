#!/bin/bash
# 2026-12-10 凌晨 04:00 启动 α 剂量扫描评测(a2/a3/a4/a5 × gpqa+aime ×3)
# 守护:swatch 循环(脚本死 60s 重拉,组级幂等);环境自检;NPU 占用顺延。
set +e
TOOLS=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8/tools/night_vptq
OUT=/mnt/share/w00608002/work/VPTQ/output/night_vptq
LOG=$OUT/night_launch.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

now=$(date +%s); t=$(date -d "04:00" +%s)
(( now >= t )) && t=$((t + 86400))
log "α 扫描调度:等待 04:00(还有 $(( (t - now) / 60 )) 分钟)"
sleep $((t - now))

# 环境自检
if ! python3 -c "import vptq" >/dev/null 2>&1; then
    log "env: vptq 丢失,重注入 .pth"
    echo /mnt/share/w00608002/work/VPTQ/VPTQ > \
        /usr/local/python3.11.10/lib/python3.11/site-packages/vptq_dev.pth
fi
rm -f $OUT/.night_halt $OUT/.repair_agent_stop

# 守护循环:alpha_sweep 退出且未 all_done → 60s 重拉
while true; do
    setsid nohup bash "${TOOLS}/alpha_sweep.sh" >> /dev/null 2>&1 &
    sweep_pid=$!
    log "alpha_sweep 已拉起(pid $sweep_pid)"
    while kill -0 $sweep_pid 2>/dev/null; do sleep 60; done
    if [ -f "$OUT/20261202/.alpha_sweep/all_done" ]; then
        log "✓ α 扫描全部完成,守护退出"
        break
    fi
    log "alpha_sweep 退出但未全部完成,60s 后重拉(幂等续跑)"
    sleep 60
done
